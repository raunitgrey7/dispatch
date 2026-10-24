"""Run one policy on one seeded episode and record what happened."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from typing import Any

from dispatch.config import ScenarioConfig
from dispatch.policies.base import Policy
from dispatch.sim.metrics import EpisodeMetrics
from dispatch.sim.world import DispatchWorld


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    """Metrics plus timing and a digest of the full trajectory."""

    scenario: str
    policy: str
    seed: int
    metrics: EpisodeMetrics
    n_decisions: int
    decision_ms_mean: float
    decision_ms_max: float
    wall_seconds: float
    digest: str

    def as_dict(self) -> dict[str, Any]:
        """Flat JSON-friendly dictionary."""
        data = asdict(self)
        data["metrics"] = self.metrics.as_dict()
        return data


def trace_digest(world: DispatchWorld) -> str:
    """SHA-256 over the event trace and final metrics; identical runs give identical digests."""
    payload = {"trace": world.trace, "metrics": world.metrics().as_dict()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def run_episode(cfg: ScenarioConfig, policy: Policy, seed: int) -> tuple[EpisodeResult, DispatchWorld]:
    """Simulate one episode; returns the result and the finished world (for replays)."""
    world = DispatchWorld(cfg)
    policy.reset(world)
    started = time.perf_counter()
    order = world.reset(seed)
    n_decisions = 0
    total_ms = 0.0
    max_ms = 0.0
    while order is not None:
        t0 = time.perf_counter()
        decision = policy.decide(world, order)
        elapsed = (time.perf_counter() - t0) * 1000.0
        total_ms += elapsed
        max_ms = max(max_ms, elapsed)
        n_decisions += 1
        order = world.act(decision)
    result = EpisodeResult(
        scenario=cfg.name,
        policy=policy.name,
        seed=seed,
        metrics=world.metrics(),
        n_decisions=n_decisions,
        decision_ms_mean=total_ms / n_decisions if n_decisions else 0.0,
        decision_ms_max=max_ms,
        wall_seconds=time.perf_counter() - started,
        digest=trace_digest(world),
    )
    return result, world
