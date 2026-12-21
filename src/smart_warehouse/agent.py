"""Transformer-augmented Double DQN components."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn


class TransformerDQN(nn.Module):
    """Encode each warehouse cell as a token and predict one Q-value per cell."""

    def __init__(self, grid_size: int = 14, channels: int = 4, d_model: int = 64, heads: int = 4):
        super().__init__()
        self.grid_size = grid_size
        self.embedding = nn.Linear(channels, d_model)
        self.position = nn.Parameter(torch.zeros(1, grid_size * grid_size, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model, heads, dim_feedforward=128, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.q_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        tokens = observation.flatten(2).transpose(1, 2)
        encoded = self.encoder(self.embedding(tokens) + self.position)
        q_values: torch.Tensor = self.q_head(encoded).squeeze(-1)
        return q_values


@dataclass
class Transition:
    state: NDArray[np.float32]
    action: int
    reward: float
    next_state: NDArray[np.float32]
    done: bool


class ReplayBuffer:
    def __init__(self, capacity: int = 10_000):
        self.buffer: deque[Transition] = deque(maxlen=capacity)

    def add(
        self,
        state: NDArray[np.float32],
        action: int,
        reward: float,
        next_state: NDArray[np.float32],
        done: bool,
    ) -> None:
        self.buffer.append(Transition(state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> list[Transition]:
        return random.sample(self.buffer, batch_size)

    def __len__(self) -> int:
        return len(self.buffer)


class DoubleDQNAgent:
    def __init__(
        self,
        observation_shape: tuple[int, ...],
        action_count: int,
        lr: float = 3e-4,
        gamma: float = 0.99,
        device: str = "cpu",
    ):
        _, height, _ = observation_shape
        self.device = torch.device(device)
        self.online = TransformerDQN(height).to(self.device)
        self.target = TransformerDQN(height).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = torch.optim.AdamW(self.online.parameters(), lr=lr)
        self.gamma, self.action_count = gamma, action_count
        self.replay = ReplayBuffer()

    def act(self, state: NDArray[np.float32], epsilon: float = 0.1) -> int:
        if random.random() < epsilon:
            return random.randrange(self.action_count)
        with torch.no_grad():
            values = self.online(torch.from_numpy(state).unsqueeze(0).to(self.device))
        return int(values.argmax().item())

    def update(self, batch_size: int = 32) -> float | None:
        if len(self.replay) < batch_size:
            return None
        batch = self.replay.sample(batch_size)
        states = torch.from_numpy(np.stack([t.state for t in batch])).to(self.device)
        next_states = torch.from_numpy(np.stack([t.next_state for t in batch])).to(self.device)
        actions = torch.tensor([t.action for t in batch], device=self.device)
        rewards = torch.tensor([t.reward for t in batch], dtype=torch.float32, device=self.device)
        dones = torch.tensor([t.done for t in batch], dtype=torch.float32, device=self.device)
        q = self.online(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_actions = self.online(next_states).argmax(1)
            next_q = self.target(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target = rewards + self.gamma * (1 - dones) * next_q
        loss = nn.functional.smooth_l1_loss(q, target)
        self.optimizer.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        nn.utils.clip_grad_norm_(self.online.parameters(), 1.0)
        self.optimizer.step()
        return float(loss.item())

    def sync_target(self) -> None:
        self.target.load_state_dict(self.online.state_dict())
