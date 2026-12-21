import numpy as np
import torch

from smart_warehouse.agent import TransformerDQN
from smart_warehouse.env import SmartWarehouseEnv


def test_environment_is_deterministic_with_seed() -> None:
    first = SmartWarehouseEnv(seed=42)
    second = SmartWarehouseEnv(seed=42)
    state_a, info_a = first.reset(seed=42)
    state_b, info_b = second.reset(seed=42)
    assert np.array_equal(state_a, state_b)
    assert np.array_equal(info_a["pallet"], info_b["pallet"])


def test_environment_step_shapes_and_bounds() -> None:
    env = SmartWarehouseEnv(seed=1)
    env.reset()
    next_state, reward, terminated, truncated, info = env.step(0)
    assert next_state.shape == env.observation_space.shape
    assert env.observation_space.contains(next_state)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert "valid_placement" in info


def test_transformer_predicts_one_value_per_action() -> None:
    model = TransformerDQN(grid_size=14)
    output = model(torch.from_numpy(np.zeros((1, 4, 14, 14), dtype=np.float32)))
    assert tuple(output.shape) == (1, 196)
