"""Baseline policies, the MLP DQN and the benchmark pipeline."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from smart_warehouse.agent import MLPDQN, DoubleDQNAgent
from smart_warehouse.benchmark import METHODS, main, markdown_table, run_benchmark
from smart_warehouse.env import SmartWarehouseEnv
from smart_warehouse.evaluate import held_out_seeds, run_episodes
from smart_warehouse.policies import greedy_nearest_policy, random_policy
from smart_warehouse.train import TrainConfig


def test_mlp_forward_shape_and_agent() -> None:
    model = MLPDQN(grid_size=5)
    assert model(torch.rand(2, 4, 5, 5), torch.rand(2, 3)).shape == (2, 25)
    agent = DoubleDQNAgent(5, architecture="mlp", double=False)
    assert isinstance(agent.online, MLPDQN)


def test_random_policy_is_legal_and_seeded() -> None:
    env = SmartWarehouseEnv(seed=0)
    obs, info = env.reset()
    mask = info["action_mask"]
    a = [random_policy(3)(obs, mask, env) for _ in range(5)]
    b = [random_policy(3)(obs, mask, env) for _ in range(5)]
    assert a == b
    assert all(mask[x] for x in a)


def test_greedy_picks_the_nearest_legal_cell() -> None:
    env = SmartWarehouseEnv(grid_size=5, pallets_per_episode=5, seed=0)
    obs, _ = env.reset()
    mask = np.ones(25, dtype=bool)
    mask[:7] = False
    assert greedy_nearest_policy()(obs, mask, env) == 7


def test_greedy_beats_random_on_held_out_episodes() -> None:
    env = SmartWarehouseEnv(grid_size=6, pallets_per_episode=12)
    seeds = held_out_seeds(5)
    greedy = run_episodes(greedy_nearest_policy(), seeds, env)
    rand = run_episodes(random_policy(0), seeds, env)
    assert greedy["mean_return"] > rand["mean_return"]
    assert greedy["mean_invalid_actions"] == rand["mean_invalid_actions"] == 0.0
    assert greedy["mean_placed"] == 12.0


def test_benchmark_report_structure(tmp_path: Path) -> None:
    base = TrainConfig(
        episodes=2, grid_size=4, pallets_per_episode=4, learning_starts=4, batch_size=4, train_every=1
    )
    report = run_benchmark([0, 1], base, eval_episodes=2, workers=1)
    assert report["setup"]["seeds"] == [0, 1]
    assert report["setup"]["env_steps_per_seed"] == 8
    assert set(report["summary"]) == set(METHODS)
    for seed_result in report["per_seed"]:
        assert seed_result["methods"]["dtqn"]["train"]["env_steps"] == 8
    table = markdown_table(report)
    assert table.count("\n| ") == len(METHODS) + 2  # header, separator, one row per method
    assert "DTQNetwork" in table


def test_benchmark_cli_writes_json_and_markdown(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(
        [
            "--seeds",
            "0",
            "--episodes",
            "1",
            "--pallets",
            "4",
            "--eval-episodes",
            "1",
            "--out",
            str(tmp_path),
        ]
    )
    report = json.loads((tmp_path / "benchmark.json").read_text())
    assert report["setup"]["train"]["pallets_per_episode"] == 4
    assert (tmp_path / "benchmark.md").read_text() in capsys.readouterr().out
