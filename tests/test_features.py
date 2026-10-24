"""Observation features."""

from __future__ import annotations

import numpy as np
import pytest

from dispatch.sim.features import (
    N_GLOBAL_FEATURES,
    N_VEHICLE_FEATURES,
    VEHICLE_FEATURE_NAMES,
    action_mask,
    global_features,
    greedy_choice,
    observation,
    observation_size,
    vehicle_features,
)
from dispatch.sim.world import DispatchWorld


def test_feature_name_tables_match_sizes() -> None:
    assert len(VEHICLE_FEATURE_NAMES) == N_VEHICLE_FEATURES
    assert observation_size(4) == 4 * N_VEHICLE_FEATURES + N_GLOBAL_FEATURES


def test_greedy_choice_is_the_argmin_and_first_wins_ties(world: DispatchWorld) -> None:
    order = world.pending
    assert order is not None
    options = world.options(order)
    costs = [o.delta_cost for o in options if o is not None]
    assert options[greedy_choice(options)].delta_cost == min(costs)
    duplicated = [options[0], options[0], options[0]]
    assert greedy_choice(duplicated) == 0


def test_greedy_choice_without_feasible_vehicle_raises() -> None:
    with pytest.raises(ValueError):
        greedy_choice([None, None])


def test_vehicle_rows_mark_exactly_one_greedy_choice(world: DispatchWorld) -> None:
    order = world.pending
    assert order is not None
    rows = vehicle_features(world, order, world.options(order))
    flag = VEHICLE_FEATURE_NAMES.index("is_greedy_choice")
    assert rows[:, flag].sum() == 1.0
    assert rows.shape == (world.cfg.n_vehicles, N_VEHICLE_FEATURES)
    assert rows[:, VEHICLE_FEATURE_NAMES.index("idle")].sum() == world.cfg.n_vehicles


def test_infeasible_vehicle_row_is_zero_and_masked(world: DispatchWorld) -> None:
    order = world.pending
    assert order is not None
    options = list(world.options(order))
    options[1] = None
    rows = vehicle_features(world, order, options)
    assert not rows[1].any()
    assert action_mask(options).tolist() == [1, 0, 1]


def test_global_features_are_in_range(world: DispatchWorld) -> None:
    order = world.pending
    assert order is not None
    g = global_features(world, order)
    assert g.shape == (N_GLOBAL_FEATURES,)
    assert np.all(g >= 0.0) and np.all(g <= 2.0)


def test_observation_concatenates_rows_then_globals(world: DispatchWorld) -> None:
    order = world.pending
    assert order is not None
    obs = observation(world, order, world.options(order))
    assert obs.shape == (observation_size(world.cfg.n_vehicles),)
    assert np.array_equal(obs[-N_GLOBAL_FEATURES:], global_features(world, order))
