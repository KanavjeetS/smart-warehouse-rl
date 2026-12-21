"""Gymnasium environment for constrained warehouse slotting.

The agent places a stream of pallets, one per step, into a ``grid_size x
grid_size`` storage grid. Row 0 is the dispatch edge, so cells with a small
row index are fast to retrieve from.

Observation (``gymnasium.spaces.Dict``):

* ``grid``  - ``(4, G, G)`` float32: occupancy, weight, retrieval frequency
  and urgency of the pallet stored in each cell (zeros when empty).
* ``pallet`` - ``(3,)`` float32: weight, frequency and urgency of the pallet
  that must be placed *now*. Without it the placement problem is not Markov:
  the reward and the safety rule both depend on this pallet.

Every ``info`` dict carries ``action_mask``: a boolean vector over the
``G * G`` cells that is ``True`` where the current pallet may legally go
(cell free and, for heavy pallets, outside the front ``G // 3`` rows).
Choosing a masked-out cell is still allowed for unmasked baselines; it costs
``INVALID_PENALTY`` and leaves the grid unchanged.

Reward for a valid placement::

    PLACEMENT_BONUS + demand * (1 - distance)
    demand   = (frequency + urgency) / 2
    distance = row / (G - 1)

so high-demand pallets earn more when stored near dispatch, and the agent has
to trade front-row cells between pallets it has not seen yet.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

Observation = dict[str, NDArray[np.float32]]
ActionMask = NDArray[np.bool_]

INVALID_PENALTY = -1.0
PLACEMENT_BONUS = 0.1
HEAVY_THRESHOLD = 0.75
PALLET_FEATURES = 3  # weight, frequency, urgency
GRID_CHANNELS = 4  # occupancy, weight, frequency, urgency


def placement_reward(row: int, grid_size: int, frequency: float, urgency: float) -> float:
    """Reward for storing a pallet with the given demand profile in ``row``."""
    distance = row / max(1, grid_size - 1)
    demand = 0.5 * (frequency + urgency)
    return float(PLACEMENT_BONUS + demand * (1.0 - distance))


class SmartWarehouseEnv(gym.Env[Observation, np.int64]):
    """Seeded pallet-slotting simulator with safety constraints and action masks."""

    metadata = {"render_modes": ["ansi"]}  # noqa: RUF012 - Gymnasium API attribute

    def __init__(
        self,
        grid_size: int = 14,
        pallets_per_episode: int = 48,
        max_steps: int | None = None,
        seed: int | None = None,
    ):
        super().__init__()
        if grid_size < 3:
            raise ValueError("grid_size must be at least 3")
        if not 1 <= pallets_per_episode <= grid_size * grid_size:
            raise ValueError("pallets_per_episode must be between 1 and grid_size**2")
        self.grid_size = grid_size
        self.pallets_per_episode = pallets_per_episode
        self.max_steps = max_steps if max_steps is not None else 2 * pallets_per_episode
        self.n_actions = grid_size * grid_size
        self.unsafe_rows = grid_size // 3
        self.observation_space = gym.spaces.Dict(
            {
                "grid": gym.spaces.Box(
                    0.0, 1.0, shape=(GRID_CHANNELS, grid_size, grid_size), dtype=np.float32
                ),
                "pallet": gym.spaces.Box(0.0, 1.0, shape=(PALLET_FEATURES,), dtype=np.float32),
            }
        )
        self.action_space = gym.spaces.Discrete(self.n_actions)
        self._init_seed = seed
        self._seeded = False
        self._grid: NDArray[np.float32] = np.zeros((GRID_CHANNELS, grid_size, grid_size), dtype=np.float32)
        self._pallet: NDArray[np.float32] = np.zeros(PALLET_FEATURES, dtype=np.float32)
        self._steps = 0
        self._placed = 0
        self._done = True

    # ------------------------------------------------------------------ helpers
    def _new_pallet(self) -> None:
        self._pallet = self.np_random.uniform(0.1, 1.0, size=PALLET_FEATURES).astype(np.float32)

    def _observation(self) -> Observation:
        return {"grid": self._grid.copy(), "pallet": self._pallet.copy()}

    def is_heavy(self, weight: float) -> bool:
        return weight > HEAVY_THRESHOLD

    def action_mask(self) -> ActionMask:
        """Cells where the *current* pallet can be placed legally."""
        free = self._grid[0] < 0.5
        if self.is_heavy(float(self._pallet[0])):
            free[: self.unsafe_rows, :] = False
        mask: ActionMask = free.reshape(-1)
        return mask

    # --------------------------------------------------------------- gym API
    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        if seed is None and not self._seeded:
            seed = self._init_seed
        super().reset(seed=seed)
        self._seeded = True
        self._grid.fill(0.0)
        self._steps = 0
        self._placed = 0
        self._done = False
        self._new_pallet()
        return self._observation(), {"action_mask": self.action_mask(), "placed": 0}

    def step(self, action: int | np.integer[Any]) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        if self._done:
            raise RuntimeError("Episode has ended; call reset() before step().")
        action = int(action)
        if not 0 <= action < self.n_actions:
            raise ValueError(f"action {action} is outside [0, {self.n_actions})")
        row, col = divmod(action, self.grid_size)
        weight, frequency, urgency = (float(x) for x in self._pallet)
        valid = bool(self.action_mask()[action])
        self._steps += 1

        info: dict[str, Any] = {"valid_placement": valid, "pallet": self._pallet.copy()}
        if valid:
            reward = placement_reward(row, self.grid_size, frequency, urgency)
            self._grid[:, row, col] = (1.0, weight, frequency, urgency)
            self._placed += 1
            info["distance"] = row / max(1, self.grid_size - 1)
            info["demand"] = 0.5 * (frequency + urgency)
        else:
            reward = INVALID_PENALTY

        terminated = self._placed >= self.pallets_per_episode
        if not terminated and valid:
            self._new_pallet()
        mask = self.action_mask() if not terminated else np.zeros(self.n_actions, dtype=bool)
        if not terminated and not mask.any():
            # No legal cell for the next pallet: the episode cannot continue.
            terminated = True
            info["dead_end"] = True
        truncated = not terminated and self._steps >= self.max_steps
        self._done = terminated or truncated
        info["placed"] = self._placed
        info["action_mask"] = mask
        return self._observation(), reward, terminated, truncated, info

    def render(self) -> str:  # type: ignore[override]  # ansi mode returns text
        return "\n".join("".join("█" if cell else "·" for cell in row) for row in self._grid[0])
