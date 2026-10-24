"""Pydantic request and response models for the API.

Bounds on seeds and episode counts are deliberate: the API runs simulations
synchronously, and a request for a thousand OR-Tools episodes would hold a
worker for an hour. The benchmark harness, not the API, is the tool for that.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

ScenarioName = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9_]+$")
PolicyName = Field(min_length=1, max_length=32, pattern=r"^[a-z_]+$")
MAX_SEEDS = 20
MAX_SEED = 2**31 - 1


class Overrides(BaseModel):
    """Scenario parameters a client may change for a what-if run."""

    model_config = ConfigDict(extra="forbid")

    expected_orders: float | None = Field(default=None, gt=0, le=600)
    n_vehicles: int | None = Field(default=None, ge=1, le=16)
    capacity: int | None = Field(default=None, ge=1, le=20)
    speed_kmh: float | None = Field(default=None, gt=0, le=80)
    travel_noise_sigma: float | None = Field(default=None, ge=0, le=1)
    congestion_peak: float | None = Field(default=None, ge=0, le=2)
    prep_minutes: float | None = Field(default=None, ge=0, le=60)

    def apply(self, base: dict[str, Any]) -> dict[str, Any]:
        """Return ``base`` with the non-null overrides applied."""
        changes = {k: v for k, v in self.model_dump().items() if v is not None}
        return {**base, **changes}


class EpisodeRequest(BaseModel):
    """Run one policy on one seeded episode."""

    model_config = ConfigDict(extra="forbid")

    scenario: str = ScenarioName
    policy: str = PolicyName
    seed: int = Field(default=1000, ge=0, le=MAX_SEED)
    overrides: Overrides | None = None


class EpisodeResponse(BaseModel):
    """Metrics of a finished episode plus the id to fetch its replay."""

    episode_id: str
    scenario: str
    policy: str
    seed: int
    metrics: dict[str, float]
    n_decisions: int
    decision_ms_mean: float
    wall_seconds: float
    digest: str


class CompareRequest(BaseModel):
    """Paired comparison of two policies on the same seeds."""

    model_config = ConfigDict(extra="forbid")

    scenario: str = ScenarioName
    policy_a: str = PolicyName
    policy_b: str = PolicyName
    seeds: int = Field(default=5, ge=1, le=MAX_SEEDS)
    first_seed: int = Field(default=1000, ge=0, le=MAX_SEED - MAX_SEEDS)
    overrides: Overrides | None = None


class CompareResponse(BaseModel):
    """Paired statistics per metric, plus the per-seed values behind them."""

    scenario: str
    policy_a: str
    policy_b: str
    seeds: list[int]
    paired: dict[str, dict[str, float]]
    per_seed: dict[str, list[dict[str, float]]]


class WhatIfRequest(BaseModel):
    """One policy across several scenarios with the same seeds."""

    model_config = ConfigDict(extra="forbid")

    policy: str = PolicyName
    scenarios: list[str] = Field(min_length=1, max_length=8)
    seeds: int = Field(default=3, ge=1, le=MAX_SEEDS)
    first_seed: int = Field(default=1000, ge=0, le=MAX_SEED - MAX_SEEDS)


class WhatIfResponse(BaseModel):
    """Mean metrics per scenario."""

    policy: str
    seeds: list[int]
    scenarios: dict[str, dict[str, float]]


class ScenarioInfo(BaseModel):
    """Summary of a scenario for the dashboard."""

    name: str
    description: str
    n_vehicles: int
    capacity: int
    expected_orders: float
    depots: int
    speed_kmh: float


class PolicyInfo(BaseModel):
    """Name and one-line description of a policy."""

    name: str
    description: str
    available: bool


class HealthResponse(BaseModel):
    """Service status."""

    status: str
    version: str
    policies: list[str]
    ortools: bool
    ppo_checkpoint: bool
    auth_required: bool
