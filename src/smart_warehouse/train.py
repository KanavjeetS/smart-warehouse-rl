"""Train the transformer Double DQN agent."""

from __future__ import annotations

import argparse
import random
from collections.abc import Sequence
from pathlib import Path

import torch

from smart_warehouse.agent import DoubleDQNAgent
from smart_warehouse.env import SmartWarehouseEnv


def train(episodes: int = 25, seed: int = 7, output: str = "saved_models/dtqnetwork.pt") -> list[float]:
    random.seed(seed)
    torch.manual_seed(seed)
    env = SmartWarehouseEnv(seed=seed)
    assert env.observation_space.shape is not None
    agent = DoubleDQNAgent(env.observation_space.shape, env.n_actions)
    returns = []
    for episode in range(episodes):
        state, _ = env.reset(seed=seed + episode)
        total = 0.0
        epsilon = max(0.05, 0.9 - episode / max(1, episodes))
        done = False
        while not done:
            action = agent.act(state, epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            agent.replay.add(state, action, reward, next_state, terminated or truncated)
            agent.update()
            state, done = next_state, terminated or truncated
            total += reward
        if episode % 5 == 0:
            agent.sync_target()
        returns.append(total)
        print(f"episode={episode + 1:03d} return={total:8.3f} epsilon={epsilon:.3f}")
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": agent.online.state_dict(), "grid_size": env.grid_size, "returns": returns}, path)
    print(f"saved checkpoint to {path}")
    return returns


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", default="saved_models/dtqnetwork.pt")
    args = parser.parse_args(argv)
    train(args.episodes, args.seed, args.output)


if __name__ == "__main__":
    main()
