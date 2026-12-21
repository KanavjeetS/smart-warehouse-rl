"""End-to-end smoke tests for the training and evaluation entry points."""

from pathlib import Path

import pytest
import torch

from smart_warehouse.evaluate import main as evaluate_main
from smart_warehouse.train import main as train_main
from smart_warehouse.viz import plot_training_curve


def test_train_then_evaluate_round_trip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    checkpoint = tmp_path / "model.pt"
    train_main(["--episodes", "2", "--seed", "3", "--output", str(checkpoint)])
    payload = torch.load(checkpoint, weights_only=True)
    assert len(payload["returns"]) == 2
    evaluate_main(["--checkpoint", str(checkpoint), "--episodes", "1"])
    assert "mean_return" in capsys.readouterr().out


def test_plot_training_curve_writes_png(tmp_path: Path) -> None:
    path = plot_training_curve([0.0, 1.0, 0.5], tmp_path / "curve.png")
    assert path.read_bytes()[:4] == b"\x89PNG"
