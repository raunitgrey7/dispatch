"""Order stream: reproducibility, calibration and marginals."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict

import numpy as np

from dispatch.config import get_scenario, tiny
from dispatch.sim.demand import arrival_times, generate_orders, intensity_shape, nearest_depot


def test_same_seed_same_orders_and_different_seed_differs() -> None:
    cfg = tiny()
    a, b, c = generate_orders(cfg, 1), generate_orders(cfg, 1), generate_orders(cfg, 2)
    assert [asdict(o) for o in a] == [asdict(o) for o in b]
    assert [o.arrival for o in a] != [o.arrival for o in c]


def test_arrivals_are_sorted_and_before_cutoff() -> None:
    cfg = tiny()
    orders = generate_orders(cfg, 5)
    arrivals = [o.arrival for o in orders]
    assert arrivals == sorted(arrivals)
    assert all(0.0 <= t < cfg.order_cutoff_minutes for t in arrivals)
    assert [o.id for o in orders] == list(range(len(orders)))


def test_mean_order_count_matches_expected_orders() -> None:
    cfg = get_scenario("baseline")
    counts = [len(arrival_times(cfg, np.random.default_rng(seed))) for seed in range(60)]
    mean = sum(counts) / len(counts)
    assert math.isclose(mean, cfg.expected_orders, rel_tol=0.06)


def test_intensity_profile_is_positive_and_bimodal() -> None:
    cutoff = 540.0
    t = np.arange(0.0, cutoff + 1.0)
    shape = intensity_shape(t, cutoff)
    assert shape.min() > 0.0
    midday, late = int(0.45 * cutoff), int(0.85 * cutoff)
    assert shape[midday] > shape[int(0.2 * cutoff)]
    assert shape[late] > shape[int(0.7 * cutoff)]


def test_locations_inside_area_and_depot_is_nearest() -> None:
    cfg = tiny()
    for o in generate_orders(cfg, 11):
        assert 0.0 <= o.x <= cfg.area_km and 0.0 <= o.y <= cfg.area_km
        assert o.depot == nearest_depot(cfg, o.x, o.y)


def test_time_fields_follow_the_promise() -> None:
    cfg = tiny()
    menu = {lt.minutes for lt in cfg.lead_times}
    for o in generate_orders(cfg, 12):
        assert math.isclose(o.ready, o.arrival + cfg.prep_minutes)
        assert math.isclose(o.due, o.arrival + o.lead_minutes)
        assert o.lead_minutes in menu
        assert o.service_minutes > 0.0
        assert o.delivered_at is None and o.vehicle is None


def test_lead_time_frequencies_match_probabilities() -> None:
    cfg = get_scenario("baseline")
    counts: Counter[float] = Counter()
    for seed in range(20):
        counts.update(o.lead_minutes for o in generate_orders(cfg, seed))
    total = sum(counts.values())
    for lt in cfg.lead_times:
        assert math.isclose(counts[lt.minutes] / total, lt.probability, abs_tol=0.03)


def test_nearest_depot_breaks_ties_to_lower_index() -> None:
    cfg = tiny()
    midpoint = ((cfg.depots[0][0] + cfg.depots[1][0]) / 2, (cfg.depots[0][1] + cfg.depots[1][1]) / 2)
    assert nearest_depot(cfg, *midpoint) == 0
