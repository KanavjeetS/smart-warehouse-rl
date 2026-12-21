# Smart Warehouse RL

Transformer-augmented Double Deep Q-Network (DTQNetwork) for constrained pallet
slotting in a simulated smart warehouse.

<p align="center">
  <img src="docs/warehouse-hero.png" alt="Illustration of a transformer-guided autonomous smart warehouse" width="100%" />
</p>

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29%2B-0081A5)](https://gymnasium.farama.org/)
[![CI](https://github.com/KanavjeetS/smart-warehouse-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/KanavjeetS/smart-warehouse-rl/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> A clean, reproducible research companion for learning warehouse slotting
> policies from spatial state, item urgency, retrieval frequency, and weight.

## Contents

- [Research context](#research-context)
- [Method at a glance](#method-at-a-glance)
- [Quickstart](#quickstart)
- [Interpreting results](#interpreting-results)
- [Repository map](#repository-map)
- [Reproducibility](#reproducibility)
- [Citation](#citation)

## Research context

This repository accompanies **“Reinforcement learning for smart warehouse
systems using transformer-augmented double deep Q-networks”**, published in
*Evolutionary Intelligence* (2026). The paper introduces a multi-head
Transformer encoder inside a Double DQN pipeline for pallet placement, with
weight stability, urgency, and retrieval frequency represented in the reward
design. The reported study uses a dual-section 14 × 14 warehouse grid and
Automated Guided Vehicle (AGV) operations.

Paper: [Springer DOI 10.1007/s12065-026-01215-1](https://doi.org/10.1007/s12065-026-01215-1)

The implementation here is an open, compact research companion and educational
baseline. It is intentionally not presented as a bit-for-bit reproduction of
the publisher’s experimental code or reported metrics.

## Method at a glance

<p align="center">
  <img src="docs/architecture.svg" alt="DTQNetwork architecture: warehouse observations become cell tokens, pass through a Transformer, and produce action values" width="92%" />
</p>

The environment emits four channels for every cell in the 14 × 14 grid
(occupancy, weight, frequency, urgency) plus the weight, frequency and urgency
of the pallet being placed, and an action mask of the cells where that pallet
may legally go. The agent embeds cells as tokens conditioned on the incoming
pallet, uses multi-head self-attention to model spatial relationships, and
predicts a Q-value for every candidate placement. Illegal cells are masked out
of action selection and of the bootstrap target; Double DQN selects the next
action with the online network while evaluating it with a slowly updated
target network.

<p align="center">
  <img src="docs/workflow.svg" alt="Research workflow from demand generation through evaluation" width="96%" />
</p>

## Repository map

| Path | Purpose |
| --- | --- |
| `src/smart_warehouse/env.py` | Gymnasium warehouse simulator and constraint logic |
| `src/smart_warehouse/agent.py` | Transformer Q-network, replay buffer, and Double DQN updates |
| `src/smart_warehouse/train.py` | Seeded training entry point with checkpoint export (`swr-train`) |
| `src/smart_warehouse/evaluate.py` | Greedy evaluation of a checkpoint (`swr-evaluate`) |
| `src/smart_warehouse/viz.py` | Training-curve plotting helper (`plot` extra) |
| `tests/` | Environment determinism, transition, model-shape and CLI smoke tests |
| `docs/` | Architecture diagram, research notes, and README hero artwork |
| `.github/workflows/` | CI: ruff, mypy, pytest with coverage on Python 3.10 to 3.13, smoke training, pip-audit |

## Quickstart

```bash
git clone https://github.com/KanavjeetS/smart-warehouse-rl.git
cd smart-warehouse-rl
make setup          # .venv with CPU-only PyTorch + dev tools
make check          # ruff, mypy --strict, pytest with coverage
make train EPISODES=2 SEED=7 CHECKPOINT=saved_models/smoke.pt
make eval CHECKPOINT=saved_models/smoke.pt
```

Without `make`:

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python -m pytest
python -m smart_warehouse.train --episodes 2 --seed 7 --output saved_models/smoke.pt
python -m smart_warehouse.evaluate --checkpoint saved_models/smoke.pt --episodes 5
```

The two-episode run checks that training writes a checkpoint and the evaluator
can load it. Increase `--episodes` for a longer training run.

## Interpreting results

The evaluator runs a greedy, masked policy with no exploration on held-out
episodes (environment seeds from `10000`; training episodes use seeds from
`1000000` upward, so the two never overlap). It reports:

- `mean_return`: average cumulative reward per evaluation episode.
- `mean_placed`: pallets stored per episode.
- `mean_invalid_actions`: illegal cells chosen (always 0 for masked policies).
- `mean_distance` / `mean_demand_weighted_distance`: how far from dispatch
  pallets end up, unweighted and weighted by each pallet's demand.

Neither metric is an improvement over a heuristic. A meaningful comparison would run both policies on identical held-out scenarios and report variability across seeds. The smoke run is not such a comparison. Load only checkpoints you created or trust.

## Reproducibility

Training accepts `--seed` and saves a PyTorch checkpoint containing model
weights, grid size, and episode returns. Checkpoints are loaded with
`torch.load(..., weights_only=True)`, so a checkpoint cannot run arbitrary
code on load. Generated checkpoints and plots are ignored by Git. No data from
the paper's experiments is included; the simulator generates synthetic
pallets from a seeded random generator.

## Citation

```bibtex
@article{dereddy2026smartwarehouse,
  title   = {Reinforcement learning for smart warehouse systems using transformer-augmented double deep Q-networks},
  author  = {Dereddy, Hitesh Reddy and Latheesh, Sankeerth and Singh, Kanav Jeet and Debnath, Narayan C.},
  journal = {Evolutionary Intelligence},
  year    = {2026},
  doi     = {10.1007/s12065-026-01215-1}
}
```

## License

Released under the [MIT License](LICENSE). See [CONTRIBUTING.md](CONTRIBUTING.md)
for the contribution workflow.
