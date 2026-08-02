# Smart Warehouse RL

Transformer-augmented Double Deep Q-Network (DTQNetwork) for constrained pallet
slotting in a simulated smart warehouse.

[![CI](https://github.com/KanavjeetS/smart-warehouse-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/KanavjeetS/smart-warehouse-rl/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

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

## What is included

- `env/warehouse_env.py` — Gymnasium-compatible 14 × 14 slotting environment.
- `agent/transformer_agent.py` — cell-token Transformer Q-network, replay
  buffer, and Double DQN update rule.
- `scripts/train.py` — seeded training entry point with checkpoint export.
- `scripts/evaluate.py` — greedy evaluation and summary metrics.
- `utils/visualization.py` — training-curve plotting helper.
- `docs/` — architecture and research notes.

## Quickstart

```bash
git clone https://github.com/KanavjeetS/smart-warehouse-rl.git
cd smart-warehouse-rl
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows:    .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/train.py --episodes 25
python scripts/evaluate.py --checkpoint saved_models/dtqnetwork.pt
```

For a fast smoke run, use `python scripts/train.py --episodes 2`.

## Reproducibility

Training accepts `--seed` and saves a PyTorch checkpoint containing model
weights, grid size, and episode returns. Generated checkpoints and plots are
ignored by Git. The included synthetic CSV is a schema example, not a claim
that the paper’s private or experimental data is contained here.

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
