"""Train a masked (Double) DQN agent on the smart-warehouse environment."""

from __future__ import annotations

import argparse
import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from smart_warehouse.agent import Architecture, DoubleDQNAgent
from smart_warehouse.env import SmartWarehouseEnv

#: Training episodes use env seeds TRAIN_SEED_BASE * (seed + 1) + episode; held-out
#: evaluation episodes use seeds below TRAIN_SEED_BASE, so the two never overlap.
TRAIN_SEED_BASE = 1_000_000


@dataclass(frozen=True)
class TrainConfig:
    episodes: int = 100
    seed: int = 7
    architecture: Architecture = "transformer"
    double: bool = True
    grid_size: int = 14
    pallets_per_episode: int = 48
    lr: float = 3e-4
    gamma: float = 0.99
    batch_size: int = 32
    buffer_size: int = 20_000
    learning_starts: int = 500
    train_every: int = 4
    target_update_interval: int = 500
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_fraction: float = 0.5

    def epsilon(self, step: int, total_steps: int) -> float:
        decay_steps = max(1, int(self.epsilon_decay_fraction * total_steps))
        frac = min(1.0, step / decay_steps)
        return self.epsilon_start + frac * (self.epsilon_end - self.epsilon_start)


@dataclass
class TrainResult:
    agent: DoubleDQNAgent
    returns: list[float]
    env_steps: int
    gradient_updates: int
    seconds: float


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - third-party code may still use the legacy global RNG
    torch.manual_seed(seed)


def train(config: TrainConfig, log_every: int = 10) -> TrainResult:
    seed_everything(config.seed)
    env = SmartWarehouseEnv(config.grid_size, config.pallets_per_episode)
    agent = DoubleDQNAgent(
        config.grid_size,
        architecture=config.architecture,
        double=config.double,
        lr=config.lr,
        gamma=config.gamma,
        buffer_size=config.buffer_size,
        seed=config.seed,
    )
    total_steps = config.episodes * config.pallets_per_episode  # masked agents never waste a step
    returns: list[float] = []
    step = updates = 0
    start = time.perf_counter()
    for episode in range(config.episodes):
        obs, info = env.reset(seed=TRAIN_SEED_BASE * (config.seed + 1) + episode)
        mask = info["action_mask"]
        total, done = 0.0, False
        while not done:
            action = agent.act(obs, mask, config.epsilon(step, total_steps))
            next_obs, reward, terminated, truncated, info = env.step(action)
            next_mask = info["action_mask"]
            # Only true terminations stop bootstrapping; time-limit truncation does not.
            agent.replay.add(obs, action, reward, next_obs, next_mask, terminated)
            step += 1
            should_train = step >= config.learning_starts and step % config.train_every == 0
            if should_train and agent.update(config.batch_size) is not None:
                updates += 1
            if step % config.target_update_interval == 0:
                agent.sync_target()
            obs, mask, total = next_obs, next_mask, total + reward
            done = terminated or truncated
        returns.append(total)
        if log_every and (episode + 1) % log_every == 0:
            print(
                f"[{config.architecture}{'' if config.double else '-vanilla'} seed={config.seed}] "
                f"episode={episode + 1:04d} return={total:7.3f} "
                f"epsilon={config.epsilon(step, total_steps):.3f}",
                flush=True,
            )
    return TrainResult(agent, returns, step, updates, time.perf_counter() - start)


def save_checkpoint(result: TrainResult, config: TrainConfig, output: str | Path) -> Path:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model": result.agent.online.state_dict(),
        "config": asdict(config),
        "returns": result.returns,
    }
    torch.save(payload, path)
    return path


def main(argv: Sequence[str] | None = None) -> None:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=defaults.episodes)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--pallets", type=int, default=defaults.pallets_per_episode)
    parser.add_argument("--vanilla", action="store_true", help="vanilla DQN target instead of Double DQN")
    parser.add_argument("--output", default="saved_models/dtqnetwork.pt")
    args = parser.parse_args(argv)
    config = TrainConfig(
        episodes=args.episodes,
        seed=args.seed,
        pallets_per_episode=args.pallets,
        double=not args.vanilla,
    )
    result = train(config)
    path = save_checkpoint(result, config, args.output)
    print(f"saved checkpoint to {path} ({result.env_steps} steps, {result.seconds:.1f}s)")


if __name__ == "__main__":
    main()
