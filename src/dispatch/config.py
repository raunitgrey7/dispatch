"""Scenario configuration and the registry of what-if scenarios.

A scenario is the complete, immutable description of a delivery world: the
map (area, depots, demand clusters), the fleet, the demand process, the
travel-time model and the objective weights. Policies never read anything that
is not in the scenario, and the benchmark records the full scenario next to
every result, so a result can always be traced back to the world it came from.

The numeric defaults describe a small urban same-day delivery operation: a
10 km square, two stores, six vans, parcels prepared in five minutes and
promised within one to two hours. The demand and travel sub-models are
documented in ``docs/EVALUATION.md``.
"""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field, model_validator

Point = tuple[float, float]


class DemandCluster(BaseModel):
    """A Gaussian neighbourhood of demand centred on ``centre`` with spread ``sigma_km``."""

    model_config = ConfigDict(frozen=True)

    centre: Point
    sigma_km: float = Field(gt=0)
    weight: float = Field(gt=0)


class LeadTime(BaseModel):
    """A promised delivery lead time (minutes after ordering) and its probability."""

    model_config = ConfigDict(frozen=True)

    minutes: float = Field(gt=0)
    probability: float = Field(gt=0, le=1)


class ObjectiveWeights(BaseModel):
    """Linear weights that turn distance and lateness into one scalar cost.

    Both weights default to one, so one kilometre of driving costs the same as
    one minute of lateness. Every policy optimises this same cost, which keeps
    the comparison fair.
    """

    model_config = ConfigDict(frozen=True)

    distance_per_km: float = Field(default=1.0, ge=0)
    late_per_minute: float = Field(default=1.0, ge=0)


class ScenarioConfig(BaseModel):
    """Everything that defines one delivery world. Immutable once built."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9_]+$")
    description: str = ""
    area_km: float = Field(default=10.0, gt=0)
    depots: tuple[Point, ...] = ((2.5, 2.5), (7.5, 7.5))
    n_vehicles: int = Field(default=6, ge=1, le=64)
    capacity: int = Field(default=6, ge=1, le=64)
    speed_kmh: float = Field(default=24.0, gt=0)
    circuity: float = Field(default=1.3, ge=1.0)
    congestion_peak: float = Field(default=0.35, ge=0)
    travel_noise_sigma: float = Field(default=0.15, ge=0)
    shift_minutes: float = Field(default=600.0, gt=0)
    order_cutoff_minutes: float = Field(default=540.0, gt=0)
    expected_orders: float = Field(default=200.0, gt=0, le=5000)
    prep_minutes: float = Field(default=5.0, ge=0)
    pickup_service_minutes: float = Field(default=1.0, ge=0)
    delivery_service_median_minutes: float = Field(default=3.0, gt=0)
    delivery_service_sigma: float = Field(default=0.35, ge=0)
    lead_times: tuple[LeadTime, ...] = (
        LeadTime(minutes=60.0, probability=0.3),
        LeadTime(minutes=90.0, probability=0.5),
        LeadTime(minutes=120.0, probability=0.2),
    )
    clusters: tuple[DemandCluster, ...] = (
        DemandCluster(centre=(2.0, 3.0), sigma_km=1.0, weight=0.3),
        DemandCluster(centre=(3.5, 7.5), sigma_km=1.0, weight=0.25),
        DemandCluster(centre=(7.0, 2.5), sigma_km=1.0, weight=0.25),
        DemandCluster(centre=(8.0, 7.0), sigma_km=1.0, weight=0.2),
    )
    uniform_fraction: float = Field(default=0.2, ge=0, le=1)
    weights: ObjectiveWeights = ObjectiveWeights()

    @model_validator(mode="after")
    def _check_consistency(self) -> ScenarioConfig:
        if self.order_cutoff_minutes > self.shift_minutes:
            raise ValueError("order_cutoff_minutes must not exceed shift_minutes")
        if not self.depots:
            raise ValueError("at least one depot is required")
        for x, y in self.depots:
            if not (0 <= x <= self.area_km and 0 <= y <= self.area_km):
                raise ValueError("depots must lie inside the service area")
        total = sum(lt.probability for lt in self.lead_times)
        if abs(total - 1.0) > 1e-9:
            raise ValueError("lead time probabilities must sum to one")
        return self

    @property
    def delivery_service_mean_minutes(self) -> float:
        """Mean of the lognormal delivery service time, used by planners."""
        return self.delivery_service_median_minutes * math.exp(self.delivery_service_sigma**2 / 2)


def baseline() -> ScenarioConfig:
    """The reference world every what-if scenario is derived from."""
    return ScenarioConfig(
        name="baseline",
        description="Two stores, six vans, about 200 orders over a ten-hour shift.",
    )


def _derive(name: str, description: str, **changes: object) -> ScenarioConfig:
    base = baseline().model_dump()
    base.update(changes)
    base["name"] = name
    base["description"] = description
    return ScenarioConfig.model_validate(base)


def build_scenarios() -> dict[str, ScenarioConfig]:
    """The named what-if scenarios used by the benchmark, the API and the dashboard.

    Each scenario changes one operational lever relative to the baseline so
    that a difference in results can be attributed to that lever.
    """
    tight = (
        LeadTime(minutes=45.0, probability=0.3),
        LeadTime(minutes=60.0, probability=0.5),
        LeadTime(minutes=90.0, probability=0.2),
    )
    return {
        "baseline": baseline(),
        "surge": _derive("surge", "Demand up 30 percent with the same fleet.", expected_orders=260.0),
        "fewer_vehicles": _derive("fewer_vehicles", "Two vans off the road, baseline demand.", n_vehicles=4),
        "tight_windows": _derive(
            "tight_windows", "Promised lead times cut to 45, 60 and 90 minutes.", lead_times=tight
        ),
        "traffic": _derive(
            "traffic",
            "Slower and noisier travel: 18 km/h, stronger peaks, 30 percent noise.",
            speed_kmh=18.0,
            congestion_peak=0.5,
            travel_noise_sigma=0.3,
        ),
        "third_depot": _derive(
            "third_depot",
            "A third store in the centre of the city.",
            depots=((2.5, 2.5), (7.5, 7.5), (5.0, 5.0)),
        ),
    }


def tiny() -> ScenarioConfig:
    """A small world for fast tests: three vans, about twenty orders."""
    return _derive(
        "tiny",
        "Test world: three vans, about twenty orders, four-hour shift.",
        n_vehicles=3,
        expected_orders=20.0,
        shift_minutes=240.0,
        order_cutoff_minutes=200.0,
    )


def get_scenario(name: str) -> ScenarioConfig:
    """Look up a scenario by name, including the test world ``tiny``."""
    if name == "tiny":
        return tiny()
    scenarios = build_scenarios()
    if name not in scenarios:
        raise KeyError(f"unknown scenario {name!r}; known: {sorted(scenarios)}")
    return scenarios[name]
