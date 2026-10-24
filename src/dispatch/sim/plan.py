"""Routes, schedule evaluation and cheapest insertion.

A vehicle's plan is a sequence of stops: pick a parcel up at its store,
deliver it to the customer, or return to a depot. The planner evaluates a
route from an anchor (where and when the vehicle will next be free, and how
many parcels it will hold) using expected travel and service times, and
reports distance, planned lateness and the end time. All policies, from the
greedy baseline to the learned agent, insert orders through the same cheapest
insertion routine so that they differ only in which vehicle they choose.

The evaluation loop is written with local variables and a per-minute speed
table because it runs tens of thousands of times per episode.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from typing import TYPE_CHECKING

from dispatch.config import Point, ScenarioConfig
from dispatch.sim.travel import TravelModel

if TYPE_CHECKING:
    from dispatch.sim.demand import Order

PICKUP = 0
DELIVER = 1
RETURN = 2
KIND_NAMES = ("pickup", "deliver", "return")


@dataclass(frozen=True, slots=True)
class Stop:
    """One planned stop: ``ref`` is an order id for pickup/deliver, a depot index for return."""

    kind: int
    ref: int


@dataclass(frozen=True, slots=True)
class Anchor:
    """Vehicle state from which the remaining route is planned."""

    x: float
    y: float
    time: float
    load: int


@dataclass(frozen=True, slots=True)
class RouteEval:
    """Planned outcome of executing a route from an anchor."""

    distance_km: float
    late_minutes: float
    end_time: float
    feasible: bool
    cost: float


@dataclass(frozen=True, slots=True)
class StopTiming:
    """Planned arrival, service start and departure at one stop."""

    arrival: float
    start: float
    depart: float


@dataclass(frozen=True, slots=True)
class Insertion:
    """The cheapest way to add one order to one vehicle's remaining route."""

    vehicle: int
    route: tuple[Stop, ...]
    pickup_pos: int
    deliver_pos: int
    delta_distance: float
    delta_late: float
    delta_cost: float
    planned_delivery: float
    end_time: float


Route = tuple[Stop, ...]


class PlanContext:
    """Shared read-only data the planner needs: orders, depots, travel and cost weights."""

    def __init__(self, cfg: ScenarioConfig, orders: list[Order], travel: TravelModel) -> None:
        self.cfg = cfg
        self.orders = orders
        self.depots: tuple[Point, ...] = cfg.depots
        self.travel = travel
        self.capacity = cfg.capacity
        self.w_distance = cfg.weights.distance_per_km
        self.w_late = cfg.weights.late_per_minute
        self.pickup_service = cfg.pickup_service_minutes
        self.delivery_service = cfg.delivery_service_mean_minutes

    def stop_xy(self, stop: Stop) -> Point:
        """Location of a stop."""
        if stop.kind == DELIVER:
            o = self.orders[stop.ref]
            return (o.x, o.y)
        if stop.kind == PICKUP:
            return self.depots[self.orders[stop.ref].depot]
        return self.depots[stop.ref]

    def evaluate(self, anchor: Anchor, route: Route) -> RouteEval:
        """Planned distance, lateness, end time and capacity feasibility of ``route``."""
        x, y, t, load = anchor.x, anchor.y, anchor.time, anchor.load
        orders, depots, cap = self.orders, self.depots, self.capacity
        travel = self.travel
        circ, speed, table = travel.circuity, travel.speed_kmh, travel.factor_table
        last = len(table) - 1
        svc_pick, svc_del = self.pickup_service, self.delivery_service
        dist = late = 0.0
        feasible = True
        for stop in route:
            kind = stop.kind
            if kind == PICKUP:
                o = orders[stop.ref]
                nx, ny = depots[o.depot]
            elif kind == DELIVER:
                o = orders[stop.ref]
                nx, ny = o.x, o.y
            else:
                nx, ny = depots[stop.ref]
            d = circ * hypot(nx - x, ny - y)
            ti = int(t)
            if ti > last:
                ti = last
            t += d / (speed * table[ti]) * 60.0
            dist += d
            x, y = nx, ny
            if kind == PICKUP:
                if t < o.ready:
                    t = o.ready
                t += svc_pick
                load += 1
                if load > cap:
                    feasible = False
            elif kind == DELIVER:
                if t > o.due:
                    late += t - o.due
                t += svc_del
                load -= 1
        return RouteEval(dist, late, t, feasible, self.w_distance * dist + self.w_late * late)

    def schedule(self, anchor: Anchor, route: Route) -> list[StopTiming]:
        """Per-stop planned times (same model as ``evaluate``, kept separate for speed)."""
        x, y, t = anchor.x, anchor.y, anchor.time
        timings: list[StopTiming] = []
        for stop in route:
            nx, ny = self.stop_xy(stop)
            t_arrive = t + self.travel.minutes_for_distance(self.travel.circuity * hypot(nx - x, ny - y), t)
            x, y = nx, ny
            if stop.kind == PICKUP:
                start = max(t_arrive, self.orders[stop.ref].ready)
                depart = start + self.pickup_service
            elif stop.kind == DELIVER:
                start = t_arrive
                depart = start + self.delivery_service
            else:
                start = depart = t_arrive
            timings.append(StopTiming(t_arrive, start, depart))
            t = depart
        return timings

    def best_insertion(self, vehicle: int, anchor: Anchor, route: Route, order: Order) -> Insertion | None:
        """Cheapest capacity-feasible placement of the order's pickup and delivery in ``route``.

        Ties keep the earliest positions, which makes the choice deterministic.
        Returns ``None`` only when no placement respects the capacity.
        """
        base = self.evaluate(anchor, route)
        pickup, deliver = Stop(PICKUP, order.id), Stop(DELIVER, order.id)
        n = len(route)
        best: tuple[float, int, int, RouteEval, Route] | None = None
        for i in range(n + 1):
            head = (*route[:i], pickup)
            for j in range(i + 1, n + 2):
                cand = (*head, *route[i : j - 1], deliver, *route[j - 1 :])
                ev = self.evaluate(anchor, cand)
                if not ev.feasible:
                    continue
                delta = ev.cost - base.cost
                if best is None or delta < best[0] - 1e-12:
                    best = (delta, i, j, ev, cand)
        if best is None:
            return None
        delta, i, j, ev, cand = best
        planned_delivery = self.schedule(anchor, cand)[j].arrival
        return Insertion(
            vehicle=vehicle,
            route=cand,
            pickup_pos=i,
            deliver_pos=j,
            delta_distance=ev.distance_km - base.distance_km,
            delta_late=ev.late_minutes - base.late_minutes,
            delta_cost=delta,
            planned_delivery=planned_delivery,
            end_time=ev.end_time,
        )

    def route_cost(self, anchor: Anchor, route: Route) -> float:
        """Planned cost of a route, infinite when capacity is violated."""
        ev = self.evaluate(anchor, route)
        return ev.cost if ev.feasible else float("inf")
