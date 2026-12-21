"""Invariants of the warehouse environment: spaces, masks, rewards, episode logic, seeding."""

from typing import Any

import numpy as np
import pytest

from smart_warehouse.env import (
    INVALID_PENALTY,
    PLACEMENT_BONUS,
    SmartWarehouseEnv,
    placement_reward,
)


def set_pallet(env: SmartWarehouseEnv, weight: float, frequency: float, urgency: float) -> None:
    env._pallet = np.array([weight, frequency, urgency], dtype=np.float32)


def test_observation_includes_grid_and_incoming_pallet() -> None:
    env = SmartWarehouseEnv(seed=0)
    obs, info = env.reset()
    assert env.observation_space.contains(obs)
    assert obs["grid"].shape == (4, 14, 14)
    assert obs["pallet"].shape == (3,)
    assert obs["pallet"].min() >= 0.1
    assert info["action_mask"].shape == (196,)
    assert info["action_mask"].dtype == np.bool_

    action = int(np.flatnonzero(info["action_mask"])[0])
    placed_pallet = obs["pallet"].copy()
    obs, _, _, _, info = env.step(action)
    assert env.observation_space.contains(obs)
    row, col = divmod(action, 14)
    # The stored cell holds exactly the pallet that was shown in the observation.
    np.testing.assert_allclose(obs["grid"][1:, row, col], placed_pallet)
    np.testing.assert_allclose(info["pallet"], placed_pallet)


def test_mask_blocks_occupied_cells() -> None:
    env = SmartWarehouseEnv(seed=1)
    env.reset()
    set_pallet(env, 0.2, 0.5, 0.5)
    env.step(20)
    set_pallet(env, 0.2, 0.5, 0.5)
    mask = env.action_mask()
    assert not mask[20]
    assert mask.sum() == 195


@pytest.mark.parametrize(("weight", "front_allowed"), [(0.9, False), (0.5, True), (0.75, True)])
def test_mask_applies_heavy_pallet_safety_rule(weight: float, front_allowed: bool) -> None:
    env = SmartWarehouseEnv(seed=2)
    env.reset()
    set_pallet(env, weight, 0.5, 0.5)
    mask = env.action_mask().reshape(14, 14)
    assert bool(mask[: env.unsafe_rows].all()) is front_allowed
    assert mask[env.unsafe_rows :].all()


def test_info_mask_matches_next_pallet() -> None:
    env = SmartWarehouseEnv(seed=3)
    _, info = env.reset()
    for _ in range(10):
        np.testing.assert_array_equal(info["action_mask"], env.action_mask())
        _, _, _, _, info = env.step(int(np.flatnonzero(info["action_mask"])[0]))


def test_invalid_action_is_penalised_and_changes_nothing() -> None:
    env = SmartWarehouseEnv(seed=4)
    obs, _ = env.reset()
    set_pallet(env, 0.9, 0.5, 0.5)  # heavy: row 0 is unsafe
    before = env._observation()
    obs, reward, terminated, truncated, info = env.step(0)
    assert reward == INVALID_PENALTY
    assert not info["valid_placement"]
    assert not terminated
    assert not truncated
    np.testing.assert_array_equal(obs["grid"], before["grid"])
    np.testing.assert_array_equal(obs["pallet"], before["pallet"])  # same pallet must still be placed


def test_reward_terms() -> None:
    env = SmartWarehouseEnv(seed=5)
    env.reset()
    set_pallet(env, 0.3, 0.8, 0.6)
    _, reward, _, _, info = env.step(2 * 14 + 5)  # row 2
    expected = PLACEMENT_BONUS + 0.7 * (1 - 2 / 13)
    assert reward == pytest.approx(expected, rel=1e-6)
    assert info["distance"] == pytest.approx(2 / 13)
    assert info["demand"] == pytest.approx(0.7, rel=1e-6)
    assert placement_reward(13, 14, 1.0, 1.0) == pytest.approx(PLACEMENT_BONUS)
    assert placement_reward(0, 14, 1.0, 1.0) == pytest.approx(PLACEMENT_BONUS + 1.0)


def test_reward_depends_on_which_pallet_goes_where() -> None:
    """Regression: the old reward's distance cost ignored the pallet, so swapping two
    pallets between a near and a far cell left the episode return unchanged."""
    hot, cold = (0.9, 0.9), (0.1, 0.1)
    hot_front = placement_reward(0, 14, *hot) + placement_reward(10, 14, *cold)
    cold_front = placement_reward(0, 14, *cold) + placement_reward(10, 14, *hot)
    assert hot_front > cold_front + 0.5


def test_episode_terminates_after_all_pallets() -> None:
    env = SmartWarehouseEnv(grid_size=5, pallets_per_episode=4, seed=6)
    _, info = env.reset()
    for i in range(4):
        _, _, terminated, truncated, info = env.step(int(np.flatnonzero(info["action_mask"])[0]))
        assert terminated is (i == 3)
        assert not truncated
    assert info["placed"] == 4
    assert not info["action_mask"].any()
    with pytest.raises(RuntimeError):
        env.step(0)


def test_step_limit_truncates_instead_of_terminating() -> None:
    env = SmartWarehouseEnv(grid_size=5, pallets_per_episode=4, max_steps=3, seed=7)
    env.reset()
    set_pallet(env, 0.2, 0.5, 0.5)
    env.step(0)
    results = [env.step(0) for _ in range(2)]  # cell 0 now occupied: two invalid steps
    _, _, terminated, truncated, info = results[-1]
    assert truncated
    assert not terminated
    assert info["action_mask"].any()  # the state is not terminal, so it can be bootstrapped


def test_dead_end_terminates(monkeypatch: pytest.MonkeyPatch) -> None:
    env = SmartWarehouseEnv(grid_size=3, pallets_per_episode=9, seed=8)
    env.reset()
    env._grid[0, 1:, :] = 1.0  # back rows full, front row free
    env._grid[0, 2, 2] = 0.0  # one free back cell
    set_pallet(env, 0.2, 0.5, 0.5)

    def heavy(self: SmartWarehouseEnv) -> None:
        set_pallet(self, 0.95, 0.5, 0.5)

    monkeypatch.setattr(SmartWarehouseEnv, "_new_pallet", heavy)
    _, _, terminated, truncated, info = env.step(8)  # fills the last back cell
    assert terminated
    assert not truncated
    assert info["dead_end"]


def test_out_of_range_action_raises() -> None:
    env = SmartWarehouseEnv(seed=9)
    env.reset()
    with pytest.raises(ValueError, match="outside"):
        env.step(196)


def test_constructor_validates_arguments() -> None:
    with pytest.raises(ValueError, match="grid_size"):
        SmartWarehouseEnv(grid_size=2)
    with pytest.raises(ValueError, match="pallets_per_episode"):
        SmartWarehouseEnv(grid_size=4, pallets_per_episode=17)


def rollout(env: SmartWarehouseEnv, seed: int) -> list[Any]:
    trace: list[Any] = []
    obs, info = env.reset(seed=seed)
    picker = np.random.default_rng(0)
    done = False
    while not done:
        action = int(picker.choice(np.flatnonzero(info["action_mask"])))
        obs, reward, terminated, truncated, info = env.step(action)
        trace.append((action, reward, obs["pallet"].tolist(), obs["grid"].sum()))
        done = terminated or truncated
    return trace


def test_determinism_under_seed() -> None:
    assert rollout(SmartWarehouseEnv(), 42) == rollout(SmartWarehouseEnv(), 42)
    assert rollout(SmartWarehouseEnv(), 42) != rollout(SmartWarehouseEnv(), 43)
    # Seed passed to the constructor is used by the first unseeded reset.
    a, b = SmartWarehouseEnv(seed=11), SmartWarehouseEnv(seed=11)
    np.testing.assert_array_equal(a.reset()[0]["pallet"], b.reset()[0]["pallet"])


def test_render_shows_occupancy() -> None:
    env = SmartWarehouseEnv(grid_size=3, pallets_per_episode=2, seed=12)
    env.reset()
    set_pallet(env, 0.2, 0.5, 0.5)
    env.step(4)
    assert env.render().splitlines()[1] == "·█·"
