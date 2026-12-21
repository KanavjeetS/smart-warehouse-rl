"""Evaluate a saved checkpoint with a greedy policy."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from smart_warehouse.agent import DoubleDQNAgent
from smart_warehouse.env import SmartWarehouseEnv


def evaluate(checkpoint: str, episodes: int = 5, seed: int = 100) -> dict[str, float]:
    env = SmartWarehouseEnv(seed=seed)
    assert env.observation_space.shape is not None
    agent = DoubleDQNAgent(env.observation_space.shape, env.n_actions)
    # weights_only=True refuses to unpickle arbitrary objects from untrusted checkpoints.
    payload = torch.load(Path(checkpoint), map_location=agent.device, weights_only=True)
    agent.online.load_state_dict(payload["model"])
    agent.target.load_state_dict(payload["model"])
    rewards, valid = [], []
    for episode in range(episodes):
        state, _ = env.reset(seed=seed + episode)
        total = 0.0
        valid_count = 0
        done = False
        while not done:
            action = agent.act(state, epsilon=0.0)
            state, reward, terminated, truncated, info = env.step(action)
            total += reward
            valid_count += int(info["valid_placement"])
            done = terminated or truncated
        rewards.append(total)
        valid.append(valid_count)
    metrics = {"mean_return": float(np.mean(rewards)), "mean_valid_placements": float(np.mean(valid))}
    print(metrics)
    return metrics


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="saved_models/dtqnetwork.pt")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args(argv)
    evaluate(args.checkpoint, args.episodes, args.seed)


if __name__ == "__main__":
    main()
