"""Gymnasium environment for constrained warehouse slotting."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

Observation = NDArray[np.float32]


class SmartWarehouseEnv(gym.Env[Observation, np.int64]):
    """A compact 14 x 14 warehouse slotting simulator.

    Each episode places pallets into a dual-section grid. The observation has
    four channels: occupancy, normalized weight, retrieval frequency, and
    urgency. Actions select one grid cell. Invalid or physically unsafe
    placements receive a penalty and leave the state unchanged.
    """

    metadata = {"render_modes": ["ansi"]}  # noqa: RUF012 - Gymnasium API attribute

    def __init__(self, grid_size: int = 14, max_steps: int = 64, seed: int | None = None):
        super().__init__()
        self.grid_size = grid_size
        self.max_steps = max_steps
        shape = (4, grid_size, grid_size)
        self.observation_space = gym.spaces.Box(0.0, 1.0, shape=shape, dtype=np.float32)
        self.n_actions = grid_size * grid_size
        self.action_space = gym.spaces.Discrete(self.n_actions)
        self._rng = np.random.default_rng(seed)
        self._state: Observation = np.zeros(shape, dtype=np.float32)
        self._current: NDArray[np.float32] = np.zeros(3, dtype=np.float32)
        self._steps = 0
        self._placed = 0

    def _new_pallet(self) -> None:
        weight = self._rng.uniform(0.1, 1.0)
        frequency = self._rng.uniform(0.1, 1.0)
        urgency = self._rng.uniform(0.1, 1.0)
        self._current = np.array([weight, frequency, urgency], dtype=np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._state.fill(0.0)
        self._steps = 0
        self._placed = 0
        self._new_pallet()
        return self._state.copy(), {"pallet": self._current.copy()}

    def step(self, action: int | np.integer[Any]) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        row, col = divmod(int(action), self.grid_size)
        weight, frequency, urgency = (float(x) for x in self._current)
        occupied = bool(self._state[0, row, col] > 0.5)
        unsafe = weight > 0.75 and row < self.grid_size // 3
        self._steps += 1

        if occupied or unsafe:
            reward = -1.0
            valid = False
        else:
            # Fast retrieval locations are close to the dispatch edge (row 0).
            distance_cost = row / max(1, self.grid_size - 1)
            reward = float(0.8 * frequency + 0.8 * urgency - 0.35 * distance_cost)
            self._state[:, row, col] = (1.0, weight, frequency, urgency)
            self._placed += 1
            valid = True

        terminated = self._placed >= min(16, self.n_actions) or self._steps >= self.max_steps
        info = {"valid_placement": valid, "placed": self._placed, "pallet": self._current.copy()}
        if not terminated:
            self._new_pallet()
        return self._state.copy(), reward, terminated, False, info

    def render(self) -> str:  # type: ignore[override]  # ansi mode returns text
        return "\n".join("".join("█" if cell else "·" for cell in row) for row in self._state[0])
