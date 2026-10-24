"""Route evaluation and cheapest insertion."""

from __future__ import annotations

import math

import pytest

from dispatch.sim.plan import DELIVER, PICKUP, Anchor, Stop
from dispatch.sim.world import DispatchWorld


def first_order(world: DispatchWorld):
    assert world.pending is not None
    return world.pending


def test_empty_route_costs_nothing(world: DispatchWorld) -> None:
    anchor = Anchor(1.0, 1.0, 10.0, 0)
    ev = world.ctx.evaluate(anchor, ())
    assert ev.distance_km == 0.0 and ev.late_minutes == 0.0 and ev.end_time == 10.0 and ev.feasible


def test_single_pickup_and_delivery_distance(world: DispatchWorld) -> None:
    o = first_order(world)
    depot = world.cfg.depots[o.depot]
    anchor = Anchor(depot[0], depot[1], o.arrival, 0)
    ev = world.ctx.evaluate(anchor, (Stop(PICKUP, o.id), Stop(DELIVER, o.id)))
    assert math.isclose(ev.distance_km, world.travel.distance_km(depot, (o.x, o.y)))
    assert ev.feasible and ev.cost >= ev.distance_km


def test_capacity_violation_is_flagged(world: DispatchWorld) -> None:
    o = first_order(world)
    anchor = Anchor(0.0, 0.0, 0.0, world.cfg.capacity)
    ev = world.ctx.evaluate(anchor, (Stop(PICKUP, o.id), Stop(DELIVER, o.id)))
    assert not ev.feasible
    assert world.ctx.route_cost(anchor, (Stop(PICKUP, o.id), Stop(DELIVER, o.id))) == math.inf


def test_lateness_accrues_when_anchor_is_late(world: DispatchWorld) -> None:
    o = first_order(world)
    anchor = Anchor(0.0, 0.0, o.due + 30.0, 0)
    ev = world.ctx.evaluate(anchor, (Stop(PICKUP, o.id), Stop(DELIVER, o.id)))
    assert ev.late_minutes > 30.0


def test_best_insertion_into_empty_route_is_pickup_then_delivery(world: DispatchWorld) -> None:
    o = first_order(world)
    ins = world.ctx.best_insertion(0, world.anchor(world.vehicles[0]), (), o)
    assert ins is not None
    assert ins.route == (Stop(PICKUP, o.id), Stop(DELIVER, o.id))
    assert ins.pickup_pos == 0 and ins.deliver_pos == 1
    assert ins.planned_delivery > world.now


def test_insertion_delta_matches_route_evaluation(world: DispatchWorld) -> None:
    o = first_order(world)
    anchor = world.anchor(world.vehicles[0])
    base = world.ctx.evaluate(anchor, ())
    ins = world.ctx.best_insertion(0, anchor, (), o)
    assert ins is not None
    full = world.ctx.evaluate(anchor, ins.route)
    assert math.isclose(ins.delta_cost, full.cost - base.cost)
    assert math.isclose(ins.delta_distance, full.distance_km - base.distance_km)


def test_insertion_keeps_existing_stops_in_order(world: DispatchWorld) -> None:
    orders = world.orders[:4]
    route = tuple(Stop(k, o.id) for o in orders[:3] for k in (PICKUP, DELIVER))
    anchor = world.anchor(world.vehicles[0])
    ins = world.ctx.best_insertion(0, anchor, route, orders[3])
    assert ins is not None
    remaining = tuple(s for s in ins.route if s.ref != orders[3].id)
    assert remaining == route
    assert ins.route.index(Stop(PICKUP, orders[3].id)) < ins.route.index(Stop(DELIVER, orders[3].id))


def test_insertion_respects_capacity(world: DispatchWorld) -> None:
    orders = world.orders[: world.cfg.capacity + 1]
    route = tuple(Stop(PICKUP, o.id) for o in orders[:-1]) + tuple(Stop(DELIVER, o.id) for o in orders[:-1])
    anchor = world.anchor(world.vehicles[0])
    ins = world.ctx.best_insertion(0, anchor, route, orders[-1])
    assert ins is not None
    assert world.ctx.evaluate(anchor, ins.route).feasible


def test_best_insertion_returns_none_when_capacity_cannot_fit(world: DispatchWorld) -> None:
    o = first_order(world)
    anchor = Anchor(0.0, 0.0, 0.0, world.cfg.capacity)
    assert world.ctx.best_insertion(0, anchor, (), o) is None


def test_schedule_is_monotone_and_waits_for_ready(world: DispatchWorld) -> None:
    o = first_order(world)
    depot = world.cfg.depots[o.depot]
    anchor = Anchor(depot[0], depot[1], 0.0, 0)
    timings = world.ctx.schedule(anchor, (Stop(PICKUP, o.id), Stop(DELIVER, o.id)))
    assert timings[0].start >= o.ready
    assert timings[0].arrival <= timings[0].start <= timings[0].depart <= timings[1].arrival


@pytest.mark.parametrize("kind", [PICKUP, DELIVER])
def test_stop_xy_points_to_store_or_customer(world: DispatchWorld, kind: int) -> None:
    o = first_order(world)
    xy = world.ctx.stop_xy(Stop(kind, o.id))
    assert xy == (world.cfg.depots[o.depot] if kind == PICKUP else (o.x, o.y))
