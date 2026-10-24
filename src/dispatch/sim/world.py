"""The discrete-event delivery world.

Time advances from event to event: an order arrives, a vehicle reaches a stop,
a vehicle finishes loading or handing over. The world pauses at every order
arrival and hands the order to a policy, which answers either with the vehicle
that should take it (the world then applies cheapest insertion) or with a
complete new plan for the fleet (validated here so that no policy can cheat).

Everything stochastic is drawn from streams derived from the episode seed:
the order stream once at reset, and travel-time noise from one stream per
vehicle consumed in leg order. The same seed therefore produces the same
customers for every policy, and the same trajectory for the same policy.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from dispatch.config import Point, ScenarioConfig
from dispatch.sim.demand import Order, generate_orders
from dispatch.sim.metrics import EpisodeMetrics, compute_metrics
from dispatch.sim.plan import (
    DELIVER,
    KIND_NAMES,
    PICKUP,
    RETURN,
    Anchor,
    Insertion,
    PlanContext,
    Route,
    Stop,
)
from dispatch.sim.travel import TravelModel

TRAVEL_STREAM = 211

EV_VEHICLE_ARRIVE = 0
EV_VEHICLE_DONE = 1
EV_ORDER = 2

IDLE = "idle"
TRAVELLING = "travelling"
SERVICING = "servicing"


class InvalidPlanError(ValueError):
    """Raised when a policy proposes a plan that breaks the world's rules."""


@dataclass(frozen=True, slots=True)
class Assign:
    """Give the pending order to one vehicle; the world inserts it at the cheapest place."""

    vehicle: int


@dataclass(frozen=True, slots=True)
class Replan:
    """Replace the remaining (uncommitted) route of every vehicle."""

    routes: dict[int, Route]


Decision = Assign | Replan


@dataclass(slots=True)
class Leg:
    """One realised vehicle movement, kept for replay and distance accounting."""

    t0: float
    x0: float
    y0: float
    t1: float
    x1: float
    y1: float
    kind: int
    ref: int


@dataclass(slots=True)
class Vehicle:
    """Mutable state of one van."""

    id: int
    home: int
    x: float
    y: float
    status: str = IDLE
    free_at: float = 0.0
    arrive_at: float = 0.0
    committed: bool = False
    plan: list[Stop] = field(default_factory=list)
    onboard: set[int] = field(default_factory=set)
    distance_km: float = 0.0
    busy_minutes: float = 0.0
    legs: list[Leg] = field(default_factory=list)
    rng: np.random.Generator | None = None

    @property
    def remainder(self) -> Route:
        """The part of the plan a policy may still change."""
        return tuple(self.plan[1:]) if self.committed else tuple(self.plan)


class DispatchWorld:
    """Simulator state machine; see the module docstring for the contract."""

    def __init__(self, cfg: ScenarioConfig) -> None:
        self.cfg = cfg
        self.travel = TravelModel(cfg)
        self.orders: list[Order] = []
        self.vehicles: list[Vehicle] = []
        self.ctx = PlanContext(cfg, self.orders, self.travel)
        self.seed = 0
        self.now = 0.0
        self.done = False
        self.pending: Order | None = None
        self.n_arrived = 0
        self.n_delivered = 0
        self.late_minutes = 0.0
        self.trace: list[dict[str, Any]] = []
        self._heap: list[tuple[float, int, int, int, int]] = []
        self._seq = 0
        self._options: tuple[int, list[Insertion | None]] | None = None

    # ------------------------------------------------------------------ lifecycle
    def reset(self, seed: int) -> Order | None:
        """Start a new episode and advance to the first decision; ``None`` if no orders."""
        self.seed = seed
        self.orders = generate_orders(self.cfg, seed)
        self.ctx = PlanContext(self.cfg, self.orders, self.travel)
        n_depots = len(self.cfg.depots)
        self.vehicles = []
        for vid in range(self.cfg.n_vehicles):
            home = vid % n_depots
            x, y = self.cfg.depots[home]
            rng = np.random.default_rng([seed, TRAVEL_STREAM, vid])
            self.vehicles.append(Vehicle(id=vid, home=home, x=x, y=y, rng=rng))
        self.now = 0.0
        self.done = False
        self.pending = None
        self.n_arrived = self.n_delivered = 0
        self.late_minutes = 0.0
        self.trace = []
        self._heap = []
        self._seq = 0
        self._options = None
        for o in self.orders:
            self._push(o.arrival, EV_ORDER, -1, o.id)
        return self._advance()

    def act(self, decision: Decision) -> Order | None:
        """Apply a decision for the pending order and run until the next one (or the end)."""
        if self.pending is None:
            raise RuntimeError("no pending order: call reset() or wait for the episode to end")
        order = self.pending
        if isinstance(decision, Assign):
            self._assign(order, decision.vehicle)
        elif isinstance(decision, Replan):
            self._replan(order, decision.routes)
        else:
            raise TypeError(f"unsupported decision {decision!r}")
        self.pending = None
        self._options = None
        return self._advance()

    # ------------------------------------------------------------------ queries
    def anchor(self, v: Vehicle) -> Anchor:
        """Where, when and how loaded the vehicle will be once its committed stop is done."""
        if not v.committed:
            return Anchor(v.x, v.y, max(self.now, v.free_at), len(v.onboard))
        stop = v.plan[0]
        x, y = self.ctx.stop_xy(stop)
        load = len(v.onboard)
        if stop.kind == PICKUP:
            load += 1
        elif stop.kind == DELIVER:
            load -= 1
        if v.status == SERVICING:
            return Anchor(x, y, v.free_at, load)
        t = v.arrive_at
        if stop.kind == PICKUP:
            t = max(t, self.orders[stop.ref].ready) + self.cfg.pickup_service_minutes
        elif stop.kind == DELIVER:
            t += self.cfg.delivery_service_mean_minutes
        return Anchor(x, y, t, load)

    def options(self, order: Order) -> list[Insertion | None]:
        """Cheapest insertion of ``order`` into every vehicle, memoised per decision."""
        if self._options is not None and self._options[0] == order.id:
            return self._options[1]
        result = [self.ctx.best_insertion(v.id, self.anchor(v), v.remainder, order) for v in self.vehicles]
        self._options = (order.id, result)
        return result

    @property
    def realised_cost(self) -> float:
        """Cost accrued so far: driven distance plus lateness of delivered orders."""
        dist = sum(v.distance_km for v in self.vehicles)
        return self.cfg.weights.distance_per_km * dist + self.cfg.weights.late_per_minute * self.late_minutes

    def metrics(self) -> EpisodeMetrics:
        """Episode metrics; meaningful once ``done`` is true."""
        return compute_metrics(self.cfg, self.orders, self.vehicles, self.now)

    def replay(self) -> dict[str, Any]:
        """Everything the dashboard needs to animate the episode."""
        return {
            "scenario": self.cfg.name,
            "seed": self.seed,
            "area_km": self.cfg.area_km,
            "shift_minutes": self.cfg.shift_minutes,
            "end_time": self.now,
            "depots": [list(d) for d in self.cfg.depots],
            "orders": [
                {
                    "id": o.id,
                    "x": o.x,
                    "y": o.y,
                    "depot": o.depot,
                    "arrival": o.arrival,
                    "due": o.due,
                    "vehicle": o.vehicle,
                    "picked_at": o.picked_at,
                    "delivered_at": o.delivered_at,
                    "late_minutes": o.late_minutes,
                }
                for o in self.orders
            ],
            "vehicles": [
                {
                    "id": v.id,
                    "home": v.home,
                    "distance_km": v.distance_km,
                    "legs": [
                        [leg.t0, leg.x0, leg.y0, leg.t1, leg.x1, leg.y1, KIND_NAMES[leg.kind], leg.ref]
                        for leg in v.legs
                    ],
                }
                for v in self.vehicles
            ],
            "events": self.trace,
        }

    # ------------------------------------------------------------------ decisions
    def _assign(self, order: Order, vehicle: int) -> None:
        if not 0 <= vehicle < len(self.vehicles):
            raise InvalidPlanError(f"vehicle index {vehicle} out of range")
        ins = self.options(order)[vehicle]
        if ins is None:
            raise InvalidPlanError(f"vehicle {vehicle} cannot take order {order.id} within capacity")
        v = self.vehicles[vehicle]
        self._set_remainder(v, ins.route)
        order.vehicle = vehicle
        order.assigned_at = self.now
        self._record("assign", v.id, order.id)
        if not v.committed:
            self._dispatch_next(v)

    def _replan(self, order: Order, routes: dict[int, Route]) -> None:
        self._validate(order, routes)
        order.assigned_at = self.now
        for v in self.vehicles:
            route = tuple(routes[v.id])
            self._set_remainder(v, route)
            for stop in route:
                if stop.kind == PICKUP:
                    self.orders[stop.ref].vehicle = v.id
        self._record("assign", order.vehicle if order.vehicle is not None else -1, order.id)
        for v in self.vehicles:
            if not v.committed:
                self._dispatch_next(v)

    def _set_remainder(self, v: Vehicle, route: Route) -> None:
        head = v.plan[:1] if v.committed else []
        v.plan = head + list(route)

    def _required_stops(self, pending: Order) -> dict[int, tuple[str, int | None]]:
        """What the plan must contain per order: ``("pair", None)``, ``("deliver", vehicle)`` or ``("none", None)``."""
        required: dict[int, tuple[str, int | None]] = {pending.id: ("pair", None)}
        for o in self.orders:
            if o.id == pending.id or o.vehicle is None or o.delivered_at is not None:
                continue
            required[o.id] = ("pair", None)
        for v in self.vehicles:
            for oid in v.onboard:
                required[oid] = ("deliver", v.id)
            if v.committed and v.plan[0].kind != RETURN:
                stop = v.plan[0]
                required[stop.ref] = ("deliver", v.id) if stop.kind == PICKUP else ("none", None)
        return required

    def _validate(self, pending: Order, routes: dict[int, Route]) -> None:
        if set(routes) != {v.id for v in self.vehicles}:
            raise InvalidPlanError("a plan must contain a route for every vehicle")
        required = self._required_stops(pending)
        seen: dict[int, tuple[int, int]] = {}
        for v in self.vehicles:
            for pos, stop in enumerate(routes[v.id]):
                if stop.kind == RETURN:
                    raise InvalidPlanError("return stops are scheduled by the world, not by plans")
                if stop.ref not in required or required[stop.ref][0] == "none":
                    raise InvalidPlanError(f"order {stop.ref} must not appear in a plan")
                key = stop.ref * 2 + stop.kind
                if key in seen:
                    raise InvalidPlanError(f"duplicate stop {KIND_NAMES[stop.kind]} for order {stop.ref}")
                seen[key] = (v.id, pos)
        self._check_required(required, seen)
        for v in self.vehicles:
            if not self.ctx.evaluate(self.anchor(v), tuple(routes[v.id])).feasible:
                raise InvalidPlanError(f"vehicle {v.id} exceeds its capacity in the proposed plan")

    @staticmethod
    def _check_required(required: dict[int, tuple[str, int | None]], seen: dict[int, tuple[int, int]]) -> None:
        for oid, (need, vehicle) in required.items():
            deliver = seen.get(oid * 2 + DELIVER)
            pickup = seen.get(oid * 2 + PICKUP)
            if need == "none":
                continue
            if deliver is None:
                raise InvalidPlanError(f"order {oid} has no delivery stop")
            if need == "deliver":
                if pickup is not None:
                    raise InvalidPlanError(f"order {oid} is already loaded and must not be picked up again")
                if deliver[0] != vehicle:
                    raise InvalidPlanError(f"order {oid} is on vehicle {vehicle} and must stay there")
            elif pickup is None:
                raise InvalidPlanError(f"order {oid} has no pickup stop")
            elif pickup[0] != deliver[0] or pickup[1] > deliver[1]:
                raise InvalidPlanError(f"order {oid} must be picked up before delivery by the same vehicle")

    # ------------------------------------------------------------------ event loop
    def _push(self, t: float, kind: int, vehicle: int, ref: int) -> None:
        self._seq += 1
        heapq.heappush(self._heap, (t, kind, self._seq, vehicle, ref))

    def _advance(self) -> Order | None:
        while self._heap:
            t, kind, _, vid, ref = heapq.heappop(self._heap)
            self.now = t
            if kind == EV_ORDER:
                order = self.orders[ref]
                self.n_arrived += 1
                self.pending = order
                self._record("order", -1, order.id)
                return order
            if kind == EV_VEHICLE_ARRIVE:
                self._on_arrive(self.vehicles[vid])
            else:
                self._on_done(self.vehicles[vid])
        self.done = True
        return None

    def _dispatch_next(self, v: Vehicle) -> None:
        """Start the next leg of ``v`` at the current time, or send it home when it has nothing to do."""
        if not v.plan:
            depot = self._nearest_depot(v.x, v.y)
            if self._at(v, self.cfg.depots[depot]):
                v.status = IDLE
                v.free_at = self.now
                return
            v.plan.append(Stop(RETURN, depot))
        stop = v.plan[0]
        nx, ny = self.ctx.stop_xy(stop)
        distance = self.travel.distance_km((v.x, v.y), (nx, ny))
        expected = self.travel.minutes_for_distance(distance, self.now)
        assert v.rng is not None
        minutes = self.travel.realised_minutes(expected, float(v.rng.standard_normal()))
        v.committed = True
        v.status = TRAVELLING
        v.arrive_at = self.now + minutes
        v.free_at = v.arrive_at
        v.distance_km += distance
        v.busy_minutes += minutes
        v.legs.append(Leg(self.now, v.x, v.y, v.arrive_at, nx, ny, stop.kind, stop.ref))
        self._record("depart", v.id, stop.ref, stop.kind)
        self._push(v.arrive_at, EV_VEHICLE_ARRIVE, v.id, stop.ref)

    def _on_arrive(self, v: Vehicle) -> None:
        stop = v.plan[0]
        v.x, v.y = self.ctx.stop_xy(stop)
        self._record("arrive", v.id, stop.ref, stop.kind)
        if stop.kind == RETURN:
            v.plan.pop(0)
            v.committed = False
            self._dispatch_next(v)
            return
        order = self.orders[stop.ref]
        if stop.kind == PICKUP:
            start = max(self.now, order.ready)
            service = self.cfg.pickup_service_minutes
        else:
            start = self.now
            service = order.service_minutes
            order.delivered_at = self.now
            self.n_delivered += 1
            self.late_minutes += order.late_minutes
        v.status = SERVICING
        v.free_at = start + service
        v.busy_minutes += service
        self._push(v.free_at, EV_VEHICLE_DONE, v.id, stop.ref)

    def _on_done(self, v: Vehicle) -> None:
        stop = v.plan.pop(0)
        order = self.orders[stop.ref]
        if stop.kind == PICKUP:
            v.onboard.add(order.id)
            order.picked_at = self.now
        else:
            v.onboard.discard(order.id)
        v.committed = False
        self._record("done", v.id, stop.ref, stop.kind)
        self._dispatch_next(v)

    # ------------------------------------------------------------------ helpers
    def _record(self, event: str, vehicle: int, ref: int, kind: int | None = None) -> None:
        entry: dict[str, Any] = {"t": self.now, "event": event, "vehicle": vehicle, "ref": ref}
        if kind is not None:
            entry["stop"] = KIND_NAMES[kind]
        self.trace.append(entry)

    def _nearest_depot(self, x: float, y: float) -> int:
        best, best_d = 0, math.inf
        for i, (dx, dy) in enumerate(self.cfg.depots):
            d = math.hypot(dx - x, dy - y)
            if d < best_d:
                best, best_d = i, d
        return best

    @staticmethod
    def _at(v: Vehicle, point: Point) -> bool:
        return math.hypot(v.x - point[0], v.y - point[1]) < 1e-9
