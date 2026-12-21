"""Q-network forward pass, masked action selection, TD targets, replay and training."""

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from smart_warehouse.agent import (
    DoubleDQNAgent,
    ReplayBuffer,
    TransformerDQN,
    build_network,
    dqn_targets,
    masked_argmax,
)
from smart_warehouse.env import SmartWarehouseEnv
from smart_warehouse.evaluate import evaluate, held_out_seeds, load_agent
from smart_warehouse.train import TRAIN_SEED_BASE, TrainConfig, save_checkpoint, train


class FixedQ(nn.Module):
    """Stub network that returns a fixed Q table regardless of input."""

    def __init__(self, q: list[list[float]]):
        super().__init__()
        self.q = torch.tensor(q)

    def forward(self, grid: torch.Tensor, pallet: torch.Tensor) -> torch.Tensor:
        return self.q


def test_transformer_forward_shape_and_pallet_conditioning() -> None:
    torch.manual_seed(0)
    model = TransformerDQN(grid_size=6)
    grid = torch.rand(3, 4, 6, 6)
    out = model(grid, torch.rand(3, 3))
    assert out.shape == (3, 36)
    assert torch.isfinite(out).all()
    light = model(grid[:1], torch.tensor([[0.1, 0.9, 0.9]]))
    heavy = model(grid[:1], torch.tensor([[0.9, 0.1, 0.1]]))
    assert not torch.allclose(light, heavy), "Q-values must depend on the incoming pallet"


def test_transformer_gradients_reach_every_parameter() -> None:
    model = TransformerDQN(grid_size=5)
    model(torch.rand(2, 4, 5, 5), torch.rand(2, 3)).sum().backward()
    missing = [name for name, p in model.named_parameters() if p.grad is None]
    assert not missing


def test_build_network_rejects_unknown_architecture() -> None:
    with pytest.raises(ValueError, match="unknown architecture"):
        build_network("cnn", 5)  # type: ignore[arg-type]


def test_masked_argmax_ignores_illegal_actions() -> None:
    q = torch.tensor([[5.0, 1.0, 2.0], [0.0, 9.0, -1.0]])
    mask = torch.tensor([[False, True, True], [True, False, True]])
    assert masked_argmax(q, mask).tolist() == [2, 0]


def test_double_dqn_target_uses_online_argmax_and_target_value() -> None:
    online = FixedQ([[1.0, 3.0, 2.0]])
    target = FixedQ([[10.0, 20.0, 30.0]])
    args = (torch.tensor([1.0]), torch.tensor([0.0]), torch.zeros(1), torch.zeros(1))
    all_legal = torch.tensor([[True, True, True]])
    double = dqn_targets(online, target, *args, next_mask=all_legal, gamma=0.5, double=True)
    vanilla = dqn_targets(online, target, *args, next_mask=all_legal, gamma=0.5, double=False)
    assert double.item() == pytest.approx(1.0 + 0.5 * 20.0)  # online picks a=1, target values it
    assert vanilla.item() == pytest.approx(1.0 + 0.5 * 30.0)  # max over target


def test_target_max_is_restricted_to_legal_next_actions() -> None:
    online = FixedQ([[1.0, 3.0, 2.0]])
    target = FixedQ([[10.0, 20.0, 30.0]])
    mask = torch.tensor([[True, False, False]])
    args = (torch.tensor([0.0]), torch.tensor([0.0]), torch.zeros(1), torch.zeros(1))
    for double in (True, False):
        value = dqn_targets(online, target, *args, next_mask=mask, gamma=1.0, double=double)
        assert value.item() == pytest.approx(10.0)


def test_terminal_and_dead_end_transitions_do_not_bootstrap() -> None:
    online = target = FixedQ([[1.0, 2.0], [1.0, 2.0]])
    rewards = torch.tensor([0.5, 0.5])
    dones = torch.tensor([1.0, 0.0])
    mask = torch.tensor([[True, True], [False, False]])
    values = dqn_targets(online, target, rewards, dones, torch.zeros(2), torch.zeros(2), mask, gamma=0.9)
    assert values.tolist() == pytest.approx([0.5, 0.5])


def test_agent_only_picks_legal_cells() -> None:
    env = SmartWarehouseEnv(grid_size=5, pallets_per_episode=5, seed=0)
    agent = DoubleDQNAgent(5, seed=0)
    obs, _ = env.reset()
    mask = np.zeros(25, dtype=bool)
    mask[[3, 17]] = True
    for epsilon in (0.0, 1.0):
        picks = {agent.act(obs, mask, epsilon) for _ in range(30)}
        assert picks <= {3, 17}
    with pytest.raises(ValueError, match="no legal action"):
        agent.act(obs, np.zeros(25, dtype=bool))


def test_update_changes_online_but_not_target() -> None:
    torch.manual_seed(0)
    env = SmartWarehouseEnv(grid_size=4, pallets_per_episode=8, seed=0)
    agent = DoubleDQNAgent(4, seed=0)
    obs, info = env.reset()
    for _ in range(8):
        action = agent.act(obs, info["action_mask"], epsilon=1.0)
        next_obs, reward, terminated, _, info = env.step(action)
        agent.replay.add(obs, action, reward, next_obs, info["action_mask"], terminated)
        obs = next_obs
    assert agent.update(batch_size=16) is None  # not enough samples yet
    before_online = [p.clone() for p in agent.online.parameters()]
    before_target = [p.clone() for p in agent.target.parameters()]
    loss = agent.update(batch_size=8)
    assert loss is not None
    assert np.isfinite(loss)
    assert any(not torch.equal(a, b) for a, b in zip(before_online, agent.online.parameters(), strict=True))
    assert all(torch.equal(a, b) for a, b in zip(before_target, agent.target.parameters(), strict=True))
    agent.sync_target()
    assert all(
        torch.equal(a, b) for a, b in zip(agent.online.parameters(), agent.target.parameters(), strict=True)
    )


def test_replay_buffer_wraps_and_samples_reproducibly() -> None:
    def fill(buffer: ReplayBuffer) -> None:
        for i in range(7):
            obs = {"grid": np.full((4, 2, 2), i, np.float32), "pallet": np.full(3, i, np.float32)}
            buffer.add(obs, i, float(i), obs, np.ones(4, dtype=bool), terminated=i == 6)

    a, b = ReplayBuffer(5, (4, 2, 2), 4, seed=3), ReplayBuffer(5, (4, 2, 2), 4, seed=3)
    fill(a)
    fill(b)
    assert len(a) == 5
    assert sorted(a.action.tolist()) == [2, 3, 4, 5, 6]  # oldest two overwritten
    sa, sb = a.sample(6, torch.device("cpu")), b.sample(6, torch.device("cpu"))
    assert torch.equal(sa.action, sb.action)
    assert sa.next_mask.dtype == torch.bool


def test_training_is_reproducible_and_checkpoint_round_trips(tmp_path: Path) -> None:
    config = TrainConfig(
        episodes=4,
        seed=1,
        grid_size=4,
        pallets_per_episode=6,
        learning_starts=8,
        batch_size=8,
        train_every=1,
        target_update_interval=5,
    )
    first, second = train(config, log_every=0), train(config, log_every=0)
    assert first.returns == second.returns
    assert first.env_steps == 24
    assert first.gradient_updates > 0

    path = save_checkpoint(first, config, tmp_path / "agent.pt")
    agent, loaded = load_agent(path)
    assert loaded == config
    for a, b in zip(agent.online.parameters(), first.agent.online.parameters(), strict=True):
        assert torch.equal(a, b)
    metrics = evaluate(path, episodes=3)
    assert metrics["mean_invalid_actions"] == 0.0  # masked greedy policy never picks an illegal cell
    assert metrics["mean_placed"] == 6.0


def test_epsilon_schedule_and_seed_ranges() -> None:
    config = TrainConfig(epsilon_start=1.0, epsilon_end=0.1, epsilon_decay_fraction=0.5)
    assert config.epsilon(0, 100) == pytest.approx(1.0)
    assert config.epsilon(25, 100) == pytest.approx(0.55)
    assert config.epsilon(80, 100) == pytest.approx(0.1)
    assert max(held_out_seeds(100)) < TRAIN_SEED_BASE
    with pytest.raises(ValueError, match="overlap"):
        held_out_seeds(10, base=TRAIN_SEED_BASE - 5)
