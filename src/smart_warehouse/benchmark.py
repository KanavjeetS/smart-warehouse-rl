"""Benchmark DTQNetwork against random, greedy and plain-DQN baselines.

Every method is evaluated on the same held-out episodes (environment seeds
``EVAL_SEED_BASE ...``), once per training seed. Learned agents are trained
from scratch for each seed; the random policy uses the seed for its own RNG;
the greedy policy is deterministic and is reported once per seed for a
uniform table. Results are written as JSON (all per-seed numbers plus the
exact configuration) and as a Markdown table.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import platform
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from smart_warehouse.env import SmartWarehouseEnv
from smart_warehouse.evaluate import EVAL_SEED_BASE, agent_policy, held_out_seeds, run_episodes
from smart_warehouse.policies import greedy_nearest_policy, random_policy
from smart_warehouse.train import TrainConfig, train

METHODS: dict[str, str] = {
    "random": "Random (legal cells)",
    "greedy": "Greedy nearest legal cell",
    "dqn_mlp": "DQN, MLP (vanilla target)",
    "dtqn": "DTQNetwork (Transformer Double DQN)",
}
METRICS = (
    "mean_return",
    "mean_placed",
    "mean_invalid_actions",
    "mean_distance",
    "mean_demand_weighted_distance",
)


def run_seed(seed: int, base: TrainConfig, eval_episodes: int) -> dict[str, Any]:
    """Train and evaluate every method for one seed (runs in a worker process)."""
    torch.set_num_threads(1)
    seeds = held_out_seeds(eval_episodes)
    env = SmartWarehouseEnv(base.grid_size, base.pallets_per_episode)
    out: dict[str, Any] = {"seed": seed, "methods": {}}
    out["methods"]["random"] = {"eval": run_episodes(random_policy(seed), seeds, env)}
    out["methods"]["greedy"] = {"eval": run_episodes(greedy_nearest_policy(), seeds, env)}
    learned = {
        "dqn_mlp": replace(base, seed=seed, architecture="mlp", double=False),
        "dtqn": replace(base, seed=seed, architecture="transformer", double=True),
    }
    for name, config in learned.items():
        result = train(config, log_every=25)
        result.agent.online.eval()
        out["methods"][name] = {
            "eval": run_episodes(agent_policy(result.agent), seeds, env),
            "train": {
                "env_steps": result.env_steps,
                "gradient_updates": result.gradient_updates,
                "seconds": round(result.seconds, 1),
                "last10_train_return": float(np.mean(result.returns[-10:])),
            },
        }
    return out


def summarise(per_seed: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, float]]]:
    summary: dict[str, dict[str, dict[str, float]]] = {}
    for method in METHODS:
        summary[method] = {}
        for metric in METRICS:
            values = np.array([s["methods"][method]["eval"][metric] for s in per_seed])
            summary[method][metric] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            }
    return summary


def markdown_table(report: dict[str, Any]) -> str:
    setup = report["setup"]
    lines = [
        f"Held-out episodes: {setup['eval_episodes']} per seed (env seeds {setup['eval_seed_range']}), "
        f"training seeds {setup['seeds']}; mean ± sample std across seeds.",
        f"Learned agents: {setup['train']['episodes']} training episodes x "
        f"{setup['train']['pallets_per_episode']} pallets = {setup['env_steps_per_seed']} env steps per seed "
        f"on CPU, one thread per worker (torch {setup['torch']}).",
        "",
        "| Method | Return ↑ | Pallets placed | Invalid actions | Demand-weighted distance ↓ |",
        "| --- | --- | --- | --- | --- |",
    ]
    for method, label in METHODS.items():
        row = report["summary"][method]

        def cell(metric: str, digits: int, row: dict[str, dict[str, float]] = row) -> str:
            return f"{row[metric]['mean']:.{digits}f} ± {row[metric]['std']:.{digits}f}"

        lines.append(
            f"| {label} | {cell('mean_return', 2)} | {cell('mean_placed', 1)} | "
            f"{cell('mean_invalid_actions', 1)} | {cell('mean_demand_weighted_distance', 4)} |"
        )
    return "\n".join(lines) + "\n"


def run_benchmark(
    seeds: Sequence[int], base: TrainConfig, eval_episodes: int, workers: int
) -> dict[str, Any]:
    start = time.perf_counter()
    if workers <= 1:
        per_seed = [run_seed(seed, base, eval_episodes) for seed in seeds]
    else:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            per_seed = list(pool.map(run_seed, seeds, [base] * len(seeds), [eval_episodes] * len(seeds)))
    eval_seeds = held_out_seeds(eval_episodes)
    return {
        "setup": {
            "seeds": list(seeds),
            "eval_episodes": eval_episodes,
            "eval_seed_range": f"{eval_seeds[0]}-{eval_seeds[-1]}",
            "eval_seed_base": EVAL_SEED_BASE,
            "env_steps_per_seed": base.episodes * base.pallets_per_episode,
            "train": asdict(base),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": "cpu",
            "cuda_available": torch.cuda.is_available(),
            "cpu_threads_per_worker": 1,
            "wall_clock_seconds": round(time.perf_counter() - start, 1),
        },
        "summary": summarise(per_seed),
        "per_seed": per_seed,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--episodes", type=int, default=TrainConfig().episodes, help="training episodes")
    parser.add_argument("--pallets", type=int, default=TrainConfig().pallets_per_episode)
    parser.add_argument("--eval-episodes", type=int, default=50)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", default="results")
    args = parser.parse_args(argv)
    base = TrainConfig(episodes=args.episodes, pallets_per_episode=args.pallets)
    report = run_benchmark(args.seeds, base, args.eval_episodes, args.workers)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    table = markdown_table(report)
    (out / "benchmark.md").write_text(table)
    print(table)


if __name__ == "__main__":
    main()
