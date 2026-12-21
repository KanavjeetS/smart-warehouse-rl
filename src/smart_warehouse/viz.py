"""Small plotting helpers for experiment outputs (requires the ``plot`` extra)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path


def plot_training_curve(
    returns: Sequence[float], output: str | Path = "artifacts/training_curve.png"
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(list(returns), color="#2563eb", linewidth=2)
    ax.set(xlabel="Episode", ylabel="Return", title="Transformer Double DQN training")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path
