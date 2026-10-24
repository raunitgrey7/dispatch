"""Road distance and travel time.

Straight-line distances are scaled by a circuity factor, the empirical ratio of
road distance to Euclidean distance (about 1.2 to 1.4 for cities). Speed falls
during two commuting peaks, and realised travel times carry multiplicative
lognormal noise with a unit mean so that planned times are unbiased. The speed
factor is tabulated per minute: planners evaluate thousands of legs per
decision and a table lookup is far cheaper than an exponential.
"""

from __future__ import annotations

import math

from dispatch.config import Point, ScenarioConfig

MORNING_PEAK_MINUTE = 60.0
EVENING_PEAK_MINUTE = 540.0
PEAK_WIDTH_MINUTES = 60.0


def commute_shape(t_minutes: float) -> float:
    """Dimensionless congestion shape in [0, 1]: two Gaussian commuting peaks."""
    a = (t_minutes - MORNING_PEAK_MINUTE) / PEAK_WIDTH_MINUTES
    b = (t_minutes - EVENING_PEAK_MINUTE) / PEAK_WIDTH_MINUTES
    return min(1.0, math.exp(-a * a) + math.exp(-b * b))


class TravelModel:
    """Distances in kilometres, times in minutes, all derived from one scenario."""

    def __init__(self, cfg: ScenarioConfig) -> None:
        self.circuity = cfg.circuity
        self.speed_kmh = cfg.speed_kmh
        self.sigma = cfg.travel_noise_sigma
        horizon = int(cfg.shift_minutes * 2) + 2
        self.factor_table: tuple[float, ...] = tuple(
            1.0 / (1.0 + cfg.congestion_peak * commute_shape(float(t))) for t in range(horizon)
        )

    def speed_factor(self, t_minutes: float) -> float:
        """Fraction of free-flow speed available at minute ``t_minutes``."""
        idx = int(t_minutes)
        if idx < 0:
            idx = 0
        elif idx >= len(self.factor_table):
            idx = len(self.factor_table) - 1
        return self.factor_table[idx]

    def distance_km(self, a: Point, b: Point) -> float:
        """Road distance between two points."""
        return self.circuity * math.hypot(a[0] - b[0], a[1] - b[1])

    def expected_minutes(self, a: Point, b: Point, depart_minute: float) -> float:
        """Planned travel time using the speed at departure."""
        return self.minutes_for_distance(self.distance_km(a, b), depart_minute)

    def minutes_for_distance(self, distance_km: float, depart_minute: float) -> float:
        """Planned travel time for a known road distance."""
        return distance_km / (self.speed_kmh * self.speed_factor(depart_minute)) * 60.0

    def realised_minutes(self, expected_minutes: float, z: float) -> float:
        """Apply unit-mean lognormal noise driven by a standard normal draw ``z``."""
        if self.sigma == 0.0:
            return expected_minutes
        return expected_minutes * math.exp(self.sigma * z - 0.5 * self.sigma * self.sigma)
