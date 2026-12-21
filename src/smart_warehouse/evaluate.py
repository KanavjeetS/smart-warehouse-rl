"""Evaluate policies on held-out, seeded warehouse episodes."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import torch

from smart_warehouse.agent import DoubleDQNAgent
from smart_warehouse.env import ActionMask, Observation, SmartWarehouseEnv
from smart_warehouse.train import TRAIN_SEED_BASE, TrainConfig

#: A policy maps (observation, action mask, env) to a cell index.
Policy = Callable[[Observation, ActionMask, SmartWarehouseEnv], int]

EVAL_SEED_BASE = 10_000


def held_out_seeds(episodes: int, base: int = EVAL_SEED_BASE) -> list[int]:
    seeds = list(range(base, base + episodes))
    if seeds and seeds[-1] >= TRAIN_SEED_BASE:
        raise ValueError("evaluation seeds would overlap the training seed range")
    return seeds


def run_episodes(policy: Policy, seeds: Sequence[int], env: SmartWarehouseEnv) -> dict[str, float]:
    """Roll ``policy`` out once per seed and average the episode metrics."""
    returns, placed, invalid, distance, weighted = [], [], [], [], []
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        total = 0.0
        bad = 0
        dist: list[float] = []
        demand_dist: list[float] = []
        done = False
        while not done:
            action = policy(obs, info["action_mask"], env)
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            if info["valid_placement"]:
                dist.append(info["distance"])
                demand_dist.append(info["demand"] * info["distance"])
            else:
                bad += 1
            done = terminated or truncated
        returns.append(total)
        placed.append(info["placed"])
        invalid.append(bad)
        distance.append(float(np.mean(dist)) if dist else 0.0)
        weighted.append(float(np.mean(demand_dist)) if demand_dist else 0.0)
    return {
        "mean_return": float(np.mean(returns)),
        "mean_placed": float(np.mean(placed)),
        "mean_invalid_actions": float(np.mean(invalid)),
        "mean_distance": float(np.mean(distance)),
        "mean_demand_weighted_distance": float(np.mean(weighted)),
    }


def agent_policy(agent: DoubleDQNAgent) -> Policy:
    def policy(obs: Observation, mask: ActionMask, env: SmartWarehouseEnv) -> int:
        return agent.act(obs, mask, epsilon=0.0)

    return policy


def load_agent(checkpoint: str | Path) -> tuple[DoubleDQNAgent, TrainConfig]:
    # weights_only=True refuses to unpickle arbitrary objects from untrusted checkpoints.
    payload: dict[str, Any] = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
    known = {f.name for f in fields(TrainConfig)}
    config = TrainConfig(**{k: v for k, v in payload["config"].items() if k in known})
    agent = DoubleDQNAgent(config.grid_size, architecture=config.architecture, double=config.double)
    agent.online.load_state_dict(payload["model"])
    agent.sync_target()
    agent.online.eval()
    return agent, config


def evaluate(checkpoint: str | Path, episodes: int = 20) -> dict[str, float]:
    agent, config = load_agent(checkpoint)
    env = SmartWarehouseEnv(config.grid_size, config.pallets_per_episode)
    return run_episodes(agent_policy(agent), held_out_seeds(episodes), env)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="saved_models/dtqnetwork.pt")
    parser.add_argument("--episodes", type=int, default=20)
    args = parser.parse_args(argv)
    print(json.dumps(evaluate(args.checkpoint, args.episodes), indent=2))


if __name__ == "__main__":
    main()
