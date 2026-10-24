"""The stochastic order stream.

Orders arrive as a non-homogeneous Poisson process whose intensity follows a
bimodal daily profile (a midday peak and a stronger late-afternoon peak before
the cut-off), sampled by thinning. Customer locations come from a mixture of
Gaussian neighbourhoods plus a uniform background, which reproduces the spatial
clustering seen in e-commerce demand. Each order is fulfilled from its nearest
store, carries a promised lead time drawn from the scenario's menu, and has a
lognormal handover time at the door.

The whole stream for an episode is drawn at reset from one seed, so every
policy evaluated on that seed faces exactly the same customers at the same
times (common random numbers).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from dispatch.config import ScenarioConfig

ORDER_STREAM = 101


@dataclass(slots=True)
class Order:
    """One customer order. Static fields are drawn at reset, realised fields during the run."""

    id: int
    arrival: float
    ready: float
    due: float
    x: float
    y: float
    depot: int
    lead_minutes: float
    service_minutes: float
    vehicle: int | None = field(default=None)
    assigned_at: float | None = field(default=None)
    picked_at: float | None = field(default=None)
    delivered_at: float | None = field(default=None)

    @property
    def late_minutes(self) -> float:
        """Minutes delivered after the promise, zero when on time or undelivered."""
        if self.delivered_at is None:
            return 0.0
        return max(0.0, self.delivered_at - self.due)


def intensity_shape(t: np.ndarray, cutoff: float) -> np.ndarray:
    """Unnormalised arrival intensity: a base load plus midday and late-afternoon peaks."""
    midday = np.exp(-(((t - 0.45 * cutoff) / (0.15 * cutoff)) ** 2))
    late = np.exp(-(((t - 0.85 * cutoff) / (0.10 * cutoff)) ** 2))
    return 0.55 + 0.9 * midday + 0.6 * late


def arrival_times(cfg: ScenarioConfig, rng: np.random.Generator) -> list[float]:
    """Sample arrival minutes by thinning a homogeneous process at the peak rate."""
    cutoff = cfg.order_cutoff_minutes
    grid = np.arange(0.0, cutoff + 1.0)
    shape = intensity_shape(grid, cutoff)
    integral = float(np.trapezoid(shape, grid))
    scale = cfg.expected_orders / integral
    lam_max = scale * float(shape.max())
    times: list[float] = []
    t = 0.0
    while True:
        t += float(rng.exponential(1.0 / lam_max))
        if t >= cutoff:
            return times
        lam_t = scale * float(intensity_shape(np.array([t]), cutoff)[0])
        if float(rng.random()) < lam_t / lam_max:
            times.append(t)


def sample_location(cfg: ScenarioConfig, rng: np.random.Generator) -> tuple[float, float]:
    """Draw a customer location from the cluster mixture, clipped to the service area."""
    if float(rng.random()) < cfg.uniform_fraction:
        x, y = rng.random(2) * cfg.area_km
        return float(x), float(y)
    weights = np.array([c.weight for c in cfg.clusters])
    weights = weights / weights.sum()
    cluster = cfg.clusters[int(rng.choice(len(cfg.clusters), p=weights))]
    x, y = rng.normal(loc=cluster.centre, scale=cluster.sigma_km)
    return float(np.clip(x, 0.0, cfg.area_km)), float(np.clip(y, 0.0, cfg.area_km))


def nearest_depot(cfg: ScenarioConfig, x: float, y: float) -> int:
    """Index of the store closest to a customer (ties go to the lower index)."""
    best, best_d = 0, math.inf
    for i, (dx, dy) in enumerate(cfg.depots):
        d = math.hypot(dx - x, dy - y)
        if d < best_d:
            best, best_d = i, d
    return best


def generate_orders(cfg: ScenarioConfig, seed: int) -> list[Order]:
    """Draw the complete order stream of one episode from ``seed``."""
    rng = np.random.default_rng([seed, ORDER_STREAM])
    times = arrival_times(cfg, rng)
    lead_minutes = np.array([lt.minutes for lt in cfg.lead_times])
    lead_probs = np.array([lt.probability for lt in cfg.lead_times])
    lead_probs = lead_probs / lead_probs.sum()
    log_median = math.log(cfg.delivery_service_median_minutes)
    orders: list[Order] = []
    for oid, arrival in enumerate(times):
        x, y = sample_location(cfg, rng)
        lead = float(lead_minutes[int(rng.choice(len(lead_minutes), p=lead_probs))])
        service = float(rng.lognormal(mean=log_median, sigma=cfg.delivery_service_sigma))
        orders.append(
            Order(
                id=oid,
                arrival=arrival,
                ready=arrival + cfg.prep_minutes,
                due=arrival + lead,
                x=x,
                y=y,
                depot=nearest_depot(cfg, x, y),
                lead_minutes=lead,
                service_minutes=service,
            )
        )
    return orders
