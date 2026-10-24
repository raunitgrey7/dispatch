"""Episode metrics.

The four headline numbers are the ones the spec asks for: on-time rate, total
distance, vehicle utilisation and late minutes. ``cost`` is the scalar every
policy optimises (distance plus weighted lateness), and it is the quantity the
paired statistics are computed on. Utilisation counts driving and handover
time only, so waiting at a store for a parcel to be ready counts as idle.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from dispatch.config import ScenarioConfig

if TYPE_CHECKING:
    from dispatch.sim.demand import Order
    from dispatch.sim.world import Vehicle


@dataclass(frozen=True, slots=True)
class EpisodeMetrics:
    """Outcome of one episode."""

    n_orders: int
    n_delivered: int
    on_time_rate: float
    late_minutes_total: float
    late_minutes_mean: float
    late_minutes_p95: float
    late_minutes_max: float
    distance_km: float
    vehicle_utilisation: float
    makespan_minutes: float
    overtime_minutes: float
    cost: float

    def as_dict(self) -> dict[str, Any]:
        """Plain dictionary for JSON output."""
        return asdict(self)


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile; deterministic and dependency-free."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, round(q / 100.0 * (len(ordered) - 1))))
    return ordered[rank]


def compute_metrics(
    cfg: ScenarioConfig, orders: list[Order], vehicles: list[Vehicle], end_time: float
) -> EpisodeMetrics:
    """Aggregate orders and vehicles into episode metrics."""
    n = len(orders)
    delivered = [o for o in orders if o.delivered_at is not None]
    late = [o.late_minutes for o in delivered]
    on_time = sum(1 for value in late if value <= 0.0)
    distance = sum(v.distance_km for v in vehicles)
    busy = sum(v.busy_minutes for v in vehicles)
    makespan = end_time
    available = len(vehicles) * max(cfg.shift_minutes, makespan)
    late_total = sum(late)
    return EpisodeMetrics(
        n_orders=n,
        n_delivered=len(delivered),
        on_time_rate=on_time / n if n else 1.0,
        late_minutes_total=late_total,
        late_minutes_mean=late_total / n if n else 0.0,
        late_minutes_p95=percentile(late, 95.0),
        late_minutes_max=max(late) if late else 0.0,
        distance_km=distance,
        vehicle_utilisation=busy / available if available else 0.0,
        makespan_minutes=makespan,
        overtime_minutes=max(0.0, end_time - cfg.shift_minutes),
        cost=cfg.weights.distance_per_km * distance + cfg.weights.late_per_minute * late_total,
    )
