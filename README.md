# Smart Warehouse RL

Transformer-augmented Double Deep Q-Network (DTQNetwork) for constrained pallet
slotting in a simulated smart warehouse: the open companion code for a
co-authored paper in *Evolutionary Intelligence* (2026).

<p align="center">
  <img src="docs/warehouse-hero.png" alt="Illustration of a transformer-guided autonomous smart warehouse" width="100%" />
</p>

[![CI](https://github.com/KanavjeetS/smart-warehouse-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/KanavjeetS/smart-warehouse-rl/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10--3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29%2B-0081A5)](https://gymnasium.farama.org/)
[![Checked with mypy](https://img.shields.io/badge/mypy-strict-2a6db2)](https://mypy-lang.org/)
[![Ruff](https://img.shields.io/badge/lint-ruff-261230)](https://docs.astral.sh/ruff/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## The problem

A warehouse receives a stream of pallets and must decide, one pallet at a
time, which storage cell each goes into. Cells near the dispatch edge are fast
to retrieve from, so they should go to pallets that are needed often and
urgently. Heavy pallets are not allowed in the front rows, and a cell holds
only one pallet. The decision is sequential: a front-row cell given to a
low-demand pallet now is not available to a high-demand pallet that arrives
later.

**One result from this repo** (5 seeds, 50 held-out episodes each, CPU,
4,800 environment steps of training per seed): the masked DTQNetwork reaches a
mean return of **27.29 ± 0.15**, against **20.08 ± 0.75** for a plain MLP DQN
trained with the same budget and **16.94 ± 0.22** for a random policy. It is
still slightly below the **27.83** of a greedy nearest-cell heuristic. The
full table and caveats are [below](#results).

## Contents

- [Research context](#research-context)
- [Architecture](#architecture)
- [Environment](#environment)
- [Results](#results)
- [Quickstart](#quickstart)
- [Repository map](#repository-map)
- [Engineering](#engineering)
- [Limits](#limits)
- [Citation](#citation)

## Research context

This repository accompanies **“Reinforcement learning for smart warehouse
systems using transformer-augmented double deep Q-networks”** by Hitesh Reddy
Dereddy, Sankeerth Latheesh, Kanav Jeet Singh and Narayan C. Debnath,
published in *Evolutionary Intelligence* (2026). The paper introduces a
multi-head Transformer encoder inside a Double DQN pipeline for pallet
placement, with weight stability, urgency and retrieval frequency represented
in the reward design, studied on a dual-section 14 × 14 warehouse grid with
Automated Guided Vehicle (AGV) operations.

Paper: [Springer DOI 10.1007/s12065-026-01215-1](https://doi.org/10.1007/s12065-026-01215-1)

This code is a compact, open re-implementation for study and extension. It is
**not** the publisher's experimental code, and it does not model AGVs or the
two warehouse sections. The numbers in this README are **not** the paper's
results and should not be compared with them.

## Architecture

```mermaid
flowchart LR
    subgraph Env["SmartWarehouseEnv (Gymnasium)"]
        G["grid 4×14×14<br/>occupancy · weight · frequency · urgency"]
        P["incoming pallet (3)<br/>weight · frequency · urgency"]
        M["action_mask (196)<br/>free cell and safety rule"]
    end
    subgraph Net["DTQNetwork"]
        T["196 cell tokens<br/>linear embed + learned position"]
        C["pallet embedding added to every token<br/>+ prepended pallet token"]
        E["Transformer encoder<br/>2 layers · 4 heads · d=64"]
        Q["Q-head: 196 Q-values"]
        T --> C --> E --> Q
    end
    G --> T
    P --> C
    Q --> A["masked ε-greedy<br/>argmax over legal cells"]
    M --> A
    A -->|"place pallet in cell"| Env
    Env -->|"(s, a, r, s', mask', terminated)"| R[("replay buffer")]
    R --> L["Double DQN loss<br/>a* = masked argmax Q_online(s')<br/>y = r + γ·(1−terminated)·Q_target(s', a*)"]
    L -->|"AdamW, grad clipping"| Net
    Net -.->|"hard sync every 500 steps"| TN["target network"]
    TN -.-> L
```

The incoming pallet conditions every cell's Q-value, because the same cell can
be a good slot for one pallet and an illegal one for another. Illegal cells
are masked in exploration, in greedy selection and in the bootstrap target, so
the agent never wastes a step on them and their Q-values never leak into
`max_a' Q(s', a')`.

## Environment

| | |
| --- | --- |
| Observation | `Dict(grid=Box(0,1,(4,G,G)), pallet=Box(0,1,(3,)))` |
| Action | `Discrete(G·G)`: one cell index, row-major from the dispatch edge (row 0) |
| Action mask | `info["action_mask"]` / `env.action_mask()`: the cell is free and, if the pallet is heavy (weight > 0.75), not in the front `G // 3` rows |
| Valid placement | reward `0.1 + demand · (1 − distance)`, where `demand = (frequency + urgency) / 2` and `distance = row / (G − 1)` |
| Invalid placement | reward `−1`; the grid is unchanged and the same pallet stays pending |
| Termination | all `pallets_per_episode` (default 48) placed, or no legal cell left for the next pallet (`info["dead_end"]`) |
| Truncation | `max_steps` reached (default `2 × pallets_per_episode`); truncated states are still bootstrapped |
| Seeding | `reset(seed=...)` goes through Gymnasium's `np_random`; identical seeds give identical episodes |

Pallet attributes are drawn uniformly from `[0.1, 1.0]`. The simulator is
synthetic: there is no real warehouse data in this repository.

## Results

`make bench` (equivalently
`python -m smart_warehouse.benchmark --seeds 0 1 2 3 4 --episodes 100 --eval-episodes 50 --workers 4`)
produced [`results/benchmark.json`](results/benchmark.json), which holds every
per-seed number and the exact config, [`results/benchmark.md`](results/benchmark.md),
and the training log [`results/benchmark.log`](results/benchmark.log). The run
took 28 minutes of wall-clock time on a 4-core cloud VM.

Held-out episodes: 50 per seed (env seeds 10000-10049), training seeds [0, 1, 2, 3, 4]; mean ± sample std across seeds.
Learned agents: 100 training episodes x 48 pallets = 4800 env steps per seed on CPU, one thread per worker (torch 2.16.0+cu132).

| Method | Return ↑ | Pallets placed | Invalid actions | Demand-weighted distance ↓ |
| --- | --- | --- | --- | --- |
| Random (legal cells) | 16.94 ± 0.22 | 48.0 ± 0.0 | 0.0 ± 0.0 | 0.2983 ± 0.0046 |
| Greedy nearest legal cell | 27.83 ± 0.00 | 48.0 ± 0.0 | 0.0 ± 0.0 | 0.0713 ± 0.0000 |
| DQN, MLP (vanilla target) | 20.08 ± 0.75 | 48.0 ± 0.0 | 0.0 ± 0.0 | 0.2330 ± 0.0156 |
| DTQNetwork (Transformer Double DQN) | 27.29 ± 0.15 | 48.0 ± 0.0 | 0.0 ± 0.0 | 0.0826 ± 0.0032 |

How to read it:

- **Budget.** Each learned agent saw 4,800 environment steps and made 1,076
  gradient updates (batch 32, one update every 4 steps). That is a very short
  training budget, chosen so the benchmark runs on a CPU in under 30 minutes.
  The DTQNetwork took 13 to 15 minutes per seed; the MLP took about 5 seconds.
- **Greedy is a strong baseline here.** Putting each pallet in the nearest
  legal cell maximises the immediate reward. The DTQNetwork ends within 2% of
  greedy's return but below it, so these numbers do not show a benefit of
  learning over the heuristic.
- **DTQNetwork vs MLP DQN.** The two differ in both the network and the
  target (Double vs vanilla), so the gap is not attributable to the
  Transformer alone. The MLP's training returns peaked around episode 50 and
  then fell (see the log), and neither network was tuned.
- **Invalid actions are 0 for every method** because every policy here uses
  the action mask.
- The greedy policy is deterministic, so its spread across seeds is 0.
- Torch was the PyPI CUDA build running on CPU only (`cuda_available: false`
  in the JSON).

## Quickstart

```bash
git clone https://github.com/KanavjeetS/smart-warehouse-rl.git
cd smart-warehouse-rl
make setup          # .venv with CPU-only PyTorch + dev tools
make check          # ruff, mypy --strict, pytest with coverage
make train EPISODES=100 SEED=7 CHECKPOINT=saved_models/dtqn.pt   # about 15 min on CPU
make eval CHECKPOINT=saved_models/dtqn.pt
make bench          # the full table above (about 30 min on 4 cores)
```

Without `make`:

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python -m pytest
python -m smart_warehouse.train --episodes 2 --seed 7 --output saved_models/smoke.pt
python -m smart_warehouse.evaluate --checkpoint saved_models/smoke.pt --episodes 20
```

Using the environment directly:

```python
from smart_warehouse import SmartWarehouseEnv
from smart_warehouse.policies import greedy_nearest_policy

env = SmartWarehouseEnv(seed=0)
policy = greedy_nearest_policy()
obs, info = env.reset()
done = False
while not done:
    action = policy(obs, info["action_mask"], env)
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
print(env.render())
```

## Repository map

| Path | Purpose |
| --- | --- |
| `src/smart_warehouse/env.py` | Gymnasium environment: observation, action mask, reward, episode logic |
| `src/smart_warehouse/agent.py` | DTQNetwork, MLP DQN, masked TD targets, replay buffer, agent |
| `src/smart_warehouse/policies.py` | Random and greedy baselines |
| `src/smart_warehouse/train.py` | `TrainConfig` and the seeded training loop (`swr-train`) |
| `src/smart_warehouse/evaluate.py` | Held-out evaluation of checkpoints and policies (`swr-evaluate`) |
| `src/smart_warehouse/benchmark.py` | Multi-seed benchmark that writes `results/` |
| `src/smart_warehouse/viz.py` | Training-curve plot helper (`plot` extra) |
| `tests/` | Env invariants, masking, rewards, targets, training, benchmark |
| `results/` | Committed benchmark output for the table above |
| `docs/` | Research summary and README artwork |

## Engineering

- Installable, typed package (`src/` layout, `py.typed`), configured in `pyproject.toml`.
- `ruff` lint and format, and `mypy --strict` over source and tests.
- 36 pytest tests with 98% line coverage. They check mask correctness,
  observation shape and contents, each reward term, termination vs truncation,
  determinism under a seed, the Double and vanilla masked targets,
  reproducible training and the checkpoint round trip.
- CI on every push and pull request: lint and types, tests on Python
  3.10–3.13 with CPU-only PyTorch, smoke training, and `pip-audit`. Every
  action is pinned to a commit SHA.
- Checkpoints are loaded with `torch.load(..., weights_only=True)` and carry
  their `TrainConfig`. Training and evaluation use disjoint environment seeds.

## Limits

- Synthetic pallets from uniform distributions, a single grid without the
  paper's two sections, and no AGV travel, congestion or retrieval events.
- The reward is a simple proxy, `0.1 + demand · (1 − distance)`. Weight enters
  only through the front-row safety rule, not through stacking or stability
  physics.
- A short CPU training budget, one hyperparameter setting and no tuning. The
  learned agent does not beat the greedy heuristic in the committed results.
- Five seeds give a rough spread, not a confidence interval that supports
  claims of statistical significance.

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
