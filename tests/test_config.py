"""Scenario configuration and registry."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from dispatch.config import LeadTime, ScenarioConfig, build_scenarios, get_scenario, tiny


def test_baseline_defaults_are_valid() -> None:
    cfg = get_scenario("baseline")
    assert cfg.n_vehicles == 6
    assert cfg.capacity == 6
    assert len(cfg.depots) == 2
    assert cfg.order_cutoff_minutes <= cfg.shift_minutes


def test_registry_has_six_named_scenarios() -> None:
    scenarios = build_scenarios()
    assert set(scenarios) == {"baseline", "surge", "fewer_vehicles", "tight_windows", "traffic", "third_depot"}
    assert all(name == cfg.name for name, cfg in scenarios.items())


@pytest.mark.parametrize(
    ("name", "field", "predicate"),
    [
        ("surge", "expected_orders", lambda v, b: v > b),
        ("fewer_vehicles", "n_vehicles", lambda v, b: v < b),
        ("traffic", "speed_kmh", lambda v, b: v < b),
        ("third_depot", "depots", lambda v, b: len(v) == len(b) + 1),
    ],
)
def test_each_scenario_changes_its_documented_lever(name: str, field: str, predicate) -> None:
    base = get_scenario("baseline")
    cfg = get_scenario(name)
    assert predicate(getattr(cfg, field), getattr(base, field))


def test_tight_windows_shortens_every_lead_time() -> None:
    base = sorted(lt.minutes for lt in get_scenario("baseline").lead_times)
    tight = sorted(lt.minutes for lt in get_scenario("tight_windows").lead_times)
    assert all(t < b for t, b in zip(tight, base, strict=True))


def test_unknown_scenario_raises_key_error() -> None:
    with pytest.raises(KeyError):
        get_scenario("does_not_exist")


def test_cutoff_after_shift_is_rejected() -> None:
    with pytest.raises(ValidationError):
        ScenarioConfig(name="bad", shift_minutes=100.0, order_cutoff_minutes=200.0)


def test_depot_outside_area_is_rejected() -> None:
    with pytest.raises(ValidationError):
        ScenarioConfig(name="bad", depots=((50.0, 1.0),))


def test_lead_time_probabilities_must_sum_to_one() -> None:
    with pytest.raises(ValidationError):
        ScenarioConfig(name="bad", lead_times=(LeadTime(minutes=60, probability=0.5),))


def test_scenario_name_pattern_is_enforced() -> None:
    with pytest.raises(ValidationError):
        ScenarioConfig(name="../etc/passwd")


def test_config_is_frozen() -> None:
    cfg = tiny()
    with pytest.raises(ValidationError):
        cfg.n_vehicles = 10  # type: ignore[misc]


def test_delivery_service_mean_exceeds_median() -> None:
    cfg = tiny()
    assert cfg.delivery_service_mean_minutes > cfg.delivery_service_median_minutes
