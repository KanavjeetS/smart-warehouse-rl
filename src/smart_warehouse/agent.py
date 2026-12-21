"""Transformer-augmented Double DQN with action masking.

Q-networks take the warehouse ``grid`` and the incoming ``pallet`` and return
one Q-value per cell. Masking is applied in action selection and in the
bootstrap target, so illegal cells are never chosen greedily and never leak
into ``max_a' Q(s', a')``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from smart_warehouse.env import GRID_CHANNELS, PALLET_FEATURES, ActionMask, Observation

Architecture = Literal["transformer", "mlp"]


class TransformerDQN(nn.Module):
    """DTQNetwork: cells become tokens, the incoming pallet conditions every token.

    The pallet is injected twice: added to every cell embedding (so each cell's
    Q-value can depend on what is being placed) and prepended as its own token
    (so attention can relate the pallet to the whole grid).
    """

    def __init__(
        self,
        grid_size: int = 14,
        channels: int = GRID_CHANNELS,
        pallet_features: int = PALLET_FEATURES,
        d_model: int = 64,
        heads: int = 4,
        layers: int = 2,
    ):
        super().__init__()
        self.grid_size = grid_size
        self.cell_embedding = nn.Linear(channels, d_model)
        self.pallet_embedding = nn.Linear(pallet_features, d_model)
        self.pallet_token = nn.Linear(pallet_features, d_model)
        self.position = nn.Parameter(torch.zeros(1, grid_size * grid_size, d_model))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, heads, dim_feedforward=2 * d_model, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.q_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, grid: torch.Tensor, pallet: torch.Tensor) -> torch.Tensor:
        cells = grid.flatten(2).transpose(1, 2)  # (B, G*G, C)
        conditioned = self.cell_embedding(cells) + self.position + self.pallet_embedding(pallet)[:, None]
        tokens = torch.cat([self.pallet_token(pallet)[:, None], conditioned], dim=1)
        encoded = self.encoder(tokens)[:, 1:]  # drop the pallet token
        q_values: torch.Tensor = self.q_head(encoded).squeeze(-1)
        return q_values


class MLPDQN(nn.Module):
    """Plain DQN baseline: flatten grid + pallet into a two-hidden-layer MLP."""

    def __init__(
        self,
        grid_size: int = 14,
        channels: int = GRID_CHANNELS,
        pallet_features: int = PALLET_FEATURES,
        hidden: int = 256,
    ):
        super().__init__()
        cells = grid_size * grid_size
        self.net = nn.Sequential(
            nn.Linear(channels * cells + pallet_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, cells),
        )

    def forward(self, grid: torch.Tensor, pallet: torch.Tensor) -> torch.Tensor:
        q_values: torch.Tensor = self.net(torch.cat([grid.flatten(1), pallet], dim=1))
        return q_values


def build_network(architecture: Architecture, grid_size: int) -> nn.Module:
    if architecture == "transformer":
        return TransformerDQN(grid_size)
    if architecture == "mlp":
        return MLPDQN(grid_size)
    raise ValueError(f"unknown architecture {architecture!r}")


def masked_argmax(q_values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Argmax over legal actions only. Rows with no legal action return index 0."""
    return q_values.masked_fill(~mask, float("-inf")).argmax(dim=-1)


def dqn_targets(
    online: nn.Module,
    target: nn.Module,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    next_grid: torch.Tensor,
    next_pallet: torch.Tensor,
    next_mask: torch.Tensor,
    gamma: float,
    double: bool = True,
) -> torch.Tensor:
    """Bootstrapped TD targets with the max restricted to legal next actions.

    ``double=True`` selects a' with the online network and evaluates it with the
    target network (Double DQN); ``double=False`` is the vanilla DQN target.
    ``dones`` must be 1 only for true terminations, never for time-limit truncation.
    """
    with torch.no_grad():
        target_q: torch.Tensor = target(next_grid, next_pallet)
        selector = online(next_grid, next_pallet) if double else target_q
        next_actions = masked_argmax(selector, next_mask)
        next_q = target_q.gather(1, next_actions.unsqueeze(1)).squeeze(1)
        has_legal = next_mask.any(dim=1).float()
        return rewards + gamma * (1.0 - dones) * has_legal * next_q


@dataclass
class Batch:
    grid: torch.Tensor
    pallet: torch.Tensor
    action: torch.Tensor
    reward: torch.Tensor
    next_grid: torch.Tensor
    next_pallet: torch.Tensor
    next_mask: torch.Tensor
    done: torch.Tensor


class ReplayBuffer:
    """Fixed-size ring buffer stored as contiguous numpy arrays, seeded for reproducibility."""

    def __init__(self, capacity: int, grid_shape: tuple[int, ...], n_actions: int, seed: int = 0):
        self.capacity = capacity
        self._rng = np.random.default_rng(seed)
        self.grid = np.zeros((capacity, *grid_shape), dtype=np.float32)
        self.pallet = np.zeros((capacity, PALLET_FEATURES), dtype=np.float32)
        self.action = np.zeros(capacity, dtype=np.int64)
        self.reward = np.zeros(capacity, dtype=np.float32)
        self.next_grid = np.zeros_like(self.grid)
        self.next_pallet = np.zeros_like(self.pallet)
        self.next_mask = np.zeros((capacity, n_actions), dtype=bool)
        self.done = np.zeros(capacity, dtype=np.float32)
        self._index = 0
        self._size = 0

    def add(
        self,
        obs: Observation,
        action: int,
        reward: float,
        next_obs: Observation,
        next_mask: ActionMask,
        terminated: bool,
    ) -> None:
        i = self._index
        self.grid[i] = obs["grid"]
        self.pallet[i] = obs["pallet"]
        self.action[i] = action
        self.reward[i] = reward
        self.next_grid[i] = next_obs["grid"]
        self.next_pallet[i] = next_obs["pallet"]
        self.next_mask[i] = next_mask
        self.done[i] = float(terminated)
        self._index = (i + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device) -> Batch:
        idx = self._rng.integers(0, self._size, size=batch_size)

        def t(array: NDArray[np.generic]) -> torch.Tensor:
            return torch.from_numpy(array[idx]).to(device)

        return Batch(
            t(self.grid),
            t(self.pallet),
            t(self.action),
            t(self.reward),
            t(self.next_grid),
            t(self.next_pallet),
            t(self.next_mask),
            t(self.done),
        )

    def __len__(self) -> int:
        return self._size


class DoubleDQNAgent:
    """Masked (Double) DQN agent over any grid+pallet Q-network."""

    def __init__(
        self,
        grid_size: int,
        architecture: Architecture = "transformer",
        double: bool = True,
        lr: float = 3e-4,
        gamma: float = 0.99,
        buffer_size: int = 20_000,
        seed: int = 0,
        device: str = "cpu",
        network_factory: Callable[[], nn.Module] | None = None,
    ):
        self.device = torch.device(device)
        self.grid_size = grid_size
        self.n_actions = grid_size * grid_size
        factory = network_factory or (lambda: build_network(architecture, grid_size))
        self.online = factory().to(self.device)
        self.target = factory().to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.AdamW(self.online.parameters(), lr=lr)
        self.gamma = gamma
        self.double = double
        self.replay = ReplayBuffer(
            buffer_size, (GRID_CHANNELS, grid_size, grid_size), self.n_actions, seed=seed
        )
        self._rng = np.random.default_rng(seed)

    def q_values(self, obs: Observation) -> torch.Tensor:
        with torch.no_grad():
            grid = torch.from_numpy(obs["grid"]).unsqueeze(0).to(self.device)
            pallet = torch.from_numpy(obs["pallet"]).unsqueeze(0).to(self.device)
            q: torch.Tensor = self.online(grid, pallet)[0]
            return q

    def act(self, obs: Observation, mask: ActionMask, epsilon: float = 0.0) -> int:
        """Epsilon-greedy over legal cells only."""
        legal = np.flatnonzero(mask)
        if legal.size == 0:
            raise ValueError("no legal action available")
        if self._rng.random() < epsilon:
            return int(self._rng.choice(legal))
        q = self.q_values(obs)
        return int(masked_argmax(q, torch.from_numpy(mask).to(self.device)).item())

    def update(self, batch_size: int = 32) -> float | None:
        if len(self.replay) < batch_size:
            return None
        b = self.replay.sample(batch_size, self.device)
        q = self.online(b.grid, b.pallet).gather(1, b.action.unsqueeze(1)).squeeze(1)
        target = dqn_targets(
            self.online,
            self.target,
            b.reward,
            b.done,
            b.next_grid,
            b.next_pallet,
            b.next_mask,
            self.gamma,
            self.double,
        )
        loss = nn.functional.smooth_l1_loss(q, target)
        self.optimizer.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        return float(loss.item())

    def sync_target(self) -> None:
        self.target.load_state_dict(self.online.state_dict())
