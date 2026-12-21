# Research summary

## Problem

Warehouse slotting must balance retrieval frequency, item urgency, physical
stability, and travel efficiency under changing demand. The accompanying paper
frames pallet placement as a sequential decision problem in a custom Gym
environment.

## Method

DTQNetwork combines a multi-head Transformer encoder with Double DQN. Each
warehouse cell is represented as a token, allowing the agent to model spatial
dependencies before producing one Q-value per candidate slot. In this
companion code the environment exposes occupancy, weight, frequency and urgency
per cell, the attributes of the pallet being placed, and a mask of legal cells
(free, and outside the front rows for heavy pallets). The reward for a valid
placement is `0.1 + demand * (1 - distance)`, so high-demand pallets are worth
more near dispatch.

## Reported findings

The paper reports improvements of up to 60% in slot utilization and 85% in time
against its comparison methods. Those figures are publisher-reported results;
this repository does not claim to reproduce them without the original
experimental configuration and data.

## Scope of this companion implementation

The code is a compact, runnable reference implementation intended for
inspection, extension, and baseline experimentation. It provides deterministic
seeding, action masking, checkpointing, held-out evaluation, random / greedy /
plain-DQN baselines and tests. Its benchmark (see the README and `results/`)
uses a short CPU training budget and is not a reproduction of the paper's
experiments. Richer AGV dynamics, the dual-section layout, ablations and
paper-specific datasets are left for future work.
