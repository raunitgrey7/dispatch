"""Travel model: distances, time-dependent speed, noise."""

from __future__ import annotations

import math

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from dispatch.config import tiny
from dispatch.sim.travel import TravelModel, commute_shape

coord = st.floats(min_value=0.0, max_value=10.0, allow_nan=False)


def test_distance_is_symmetric_and_scaled_by_circuity() -> None:
    cfg = tiny()
    travel = TravelModel(cfg)
    a, b = (1.0, 2.0), (4.0, 6.0)
    assert travel.distance_km(a, b) == travel.distance_km(b, a)
    assert math.isclose(travel.distance_km(a, b), cfg.circuity * 5.0)


@given(ax=coord, ay=coord, bx=coord, by=coord, cx=coord, cy=coord)
def test_distance_obeys_triangle_inequality(ax, ay, bx, by, cx, cy) -> None:
    travel = TravelModel(tiny())
    a, b, c = (ax, ay), (bx, by), (cx, cy)
    assert travel.distance_km(a, c) <= travel.distance_km(a, b) + travel.distance_km(b, c) + 1e-9


def test_off_peak_time_matches_free_flow_speed() -> None:
    cfg = tiny()
    travel = TravelModel(cfg)
    minutes = travel.minutes_for_distance(cfg.speed_kmh, 300.0)
    assert math.isclose(minutes, 60.0, rel_tol=0.02)


def test_peak_travel_is_slower_than_off_peak() -> None:
    travel = TravelModel(tiny())
    assert travel.minutes_for_distance(5.0, 60.0) > travel.minutes_for_distance(5.0, 300.0)


def test_speed_factor_clamps_outside_the_table() -> None:
    travel = TravelModel(tiny())
    assert travel.speed_factor(-50.0) == travel.speed_factor(0.0)
    assert travel.speed_factor(1e6) == travel.factor_table[-1]


def test_commute_shape_is_bounded() -> None:
    values = [commute_shape(float(t)) for t in range(0, 1200, 7)]
    assert all(0.0 <= v <= 1.0 for v in values)
    assert max(values) > 0.9


def test_noise_has_unit_mean_and_zero_sigma_is_exact() -> None:
    travel = TravelModel(tiny())
    rng = np.random.default_rng(3)
    draws = np.array([travel.realised_minutes(10.0, float(z)) for z in rng.standard_normal(20000)])
    assert math.isclose(draws.mean(), 10.0, rel_tol=0.02)
    quiet = TravelModel(tiny().model_copy(update={"travel_noise_sigma": 0.0}))
    assert quiet.realised_minutes(10.0, 2.5) == 10.0
