"""Small plotting helpers for experiment outputs."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_training_curve(returns: list[float], output: str | Path = "artifacts/training_curve.png") -> Path:
    path = Path(output); path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(np.asarray(returns), color="#2563eb", linewidth=2)
    ax.set(xlabel="Episode", ylabel="Return", title="Transformer Double DQN training")
    ax.grid(alpha=0.25); fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)
    return path
