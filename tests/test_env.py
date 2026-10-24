"""Gymnasium wrapper."""

from __future__ import annotations

import math

import numpy as np
import pytest

from dispatch.sim.env import DispatchEnv
from dispatch.sim.features import observation_size


def run_to_end(env: DispatchEnv, seed: int) -> tuple[float, dict]:
    _, info = env.reset(seed=seed)
    total = 0.0
    done = False
    while not done:
        action = int(np.argmax(info["action_mask"]))
        _, reward, terminated, truncated, info = env.step(action)
        total += reward
        done = terminated or truncated
    return total, info


def test_spaces_match_the_fleet(tiny_cfg) -> None:
    env = DispatchEnv(tiny_cfg)
    assert env.action_space.n == tiny_cfg.n_vehicles
    assert env.observation_space.shape == (observation_size(tiny_cfg.n_vehicles),)


def test_reset_observation_is_finite_and_shaped(tiny_cfg) -> None:
    env = DispatchEnv(tiny_cfg)
    obs, info = env.reset(seed=1)
    assert obs.shape == env.observation_space.shape
    assert obs.dtype == np.float32 and np.all(np.isfinite(obs))
    assert info["action_mask"].tolist() == [1] * tiny_cfg.n_vehicles
    assert info["order_id"] == 0


def test_rewards_sum_to_minus_scaled_cost(tiny_cfg) -> None:
    env = DispatchEnv(tiny_cfg)
    total, info = run_to_end(env, 5)
    assert math.isclose(-total * env.reward_scale, info["metrics"]["cost"], rel_tol=1e-9)
    assert info["metrics"]["n_delivered"] == info["metrics"]["n_orders"]


def test_rewards_are_never_positive(tiny_cfg) -> None:
    env = DispatchEnv(tiny_cfg)
    _, info = env.reset(seed=2)
    done = False
    while not done:
        _, reward, terminated, truncated, info = env.step(int(np.argmax(info["action_mask"])))
        assert reward <= 0.0
        done = terminated or truncated


def test_reset_without_seed_uses_a_counter(tiny_cfg) -> None:
    a = DispatchEnv(tiny_cfg)
    b = DispatchEnv(tiny_cfg)
    obs_a, info_a = a.reset()
    obs_b, info_b = b.reset()
    assert np.array_equal(obs_a, obs_b) and info_a["seed"] == info_b["seed"] == 0
    _, info_next = a.reset()
    assert info_next["seed"] == 1


def test_invalid_action_raises(tiny_cfg) -> None:
    env = DispatchEnv(tiny_cfg)
    env.reset(seed=1)
    with pytest.raises(Exception, match="out of range"):
        env.step(tiny_cfg.n_vehicles)


def test_terminal_step_returns_zero_observation(tiny_cfg) -> None:
    env = DispatchEnv(tiny_cfg)
    _, info = env.reset(seed=4)
    done = False
    while not done:
        obs, _, terminated, truncated, info = env.step(int(np.argmax(info["action_mask"])))
        done = terminated or truncated
    assert not np.any(obs)
    assert "metrics" in info and info["action_mask"].sum() == 0
