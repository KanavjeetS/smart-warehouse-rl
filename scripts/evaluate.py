"""Evaluate a saved checkpoint with a greedy policy."""

from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from agent.transformer_agent import DoubleDQNAgent
from env.warehouse_env import SmartWarehouseEnv


def evaluate(checkpoint: str, episodes: int = 5, seed: int = 100) -> dict[str, float]:
    env = SmartWarehouseEnv(seed=seed)
    agent = DoubleDQNAgent(env.observation_space.shape, env.action_space.n)
    payload = torch.load(Path(checkpoint), map_location=agent.device)
    agent.online.load_state_dict(payload["model"])
    agent.target.load_state_dict(payload["model"])
    rewards, valid = [], []
    for episode in range(episodes):
        state, _ = env.reset(seed=seed + episode)
        total = 0.0; valid_count = 0; done = False
        while not done:
            action = agent.act(state, epsilon=0.0)
            state, reward, terminated, truncated, info = env.step(action)
            total += reward; valid_count += int(info["valid_placement"])
            done = terminated or truncated
        rewards.append(total); valid.append(valid_count)
    metrics = {"mean_return": float(np.mean(rewards)), "mean_valid_placements": float(np.mean(valid))}
    print(metrics)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="saved_models/dtqnetwork.pt")
    parser.add_argument("--episodes", type=int, default=5)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.episodes)
