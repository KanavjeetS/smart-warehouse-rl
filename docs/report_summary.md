# Research summary

## Problem

Warehouse slotting must balance retrieval frequency, item urgency, physical
stability, and travel efficiency under changing demand. The accompanying paper
frames pallet placement as a sequential decision problem in a custom Gym
environment.

## Method

DTQNetwork combines a multi-head Transformer encoder with Double DQN. Each
warehouse cell is represented as a token, allowing the agent to model spatial
dependencies before producing one Q-value per candidate slot. The environment
rejects occupied or unsafe placements and exposes occupancy, weight, frequency,
and urgency as observation channels.

## Reported findings

The paper reports improvements of up to 60% in slot utilization and 85% in time
against its comparison methods. Those figures are publisher-reported results;
this repository does not claim to reproduce them without the original
experimental configuration and data.

## Scope of this companion implementation

The code is a compact, runnable reference implementation intended for
inspection, extension, and baseline experimentation. It provides deterministic
seeding, checkpointing, evaluation, and tests, while leaving room for richer
AGV dynamics, baselines, ablations, and paper-specific datasets.
