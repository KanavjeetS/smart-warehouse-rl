"""Non-learning baseline policies with the same signature as a trained agent."""

from __future__ import annotations

import numpy as np

from smart_warehouse.env import ActionMask, Observation, SmartWarehouseEnv
from smart_warehouse.evaluate import Policy


def random_policy(seed: int) -> Policy:
    """Uniformly random over legal cells (never wastes a step on an illegal cell)."""
    rng = np.random.default_rng(seed)

    def policy(obs: Observation, mask: ActionMask, env: SmartWarehouseEnv) -> int:
        return int(rng.choice(np.flatnonzero(mask)))

    return policy


def greedy_nearest_policy() -> Policy:
    """Myopic greedy: the legal cell closest to dispatch (lowest row, then lowest column).

    Because the per-step reward only decreases with row, this is exactly the
    policy that maximises the *immediate* reward. It ignores pallet demand, so
    it fills the front rows first-come first-served.
    """

    def policy(obs: Observation, mask: ActionMask, env: SmartWarehouseEnv) -> int:
        return int(np.flatnonzero(mask)[0])  # cells are numbered row-major from row 0

    return policy
