"""Discrete-event world: invariants, decisions, validation, determinism."""

from __future__ import annotations

import math
from collections import defaultdict
from itertools import pairwise

import pytest

from dispatch.config import tiny
from dispatch.eval.runner import trace_digest
from dispatch.policies.greedy import NearestPolicy
from dispatch.sim.plan import DELIVER, PICKUP, RETURN, Stop
from dispatch.sim.world import Assign, DispatchWorld, InvalidPlanError, Replan
from tests.conftest import TEST_SEED, play_greedy


def test_reset_returns_first_order_and_pending(world: DispatchWorld) -> None:
    assert world.pending is not None
    assert world.pending.id == 0
    assert world.now == world.pending.arrival
    assert not world.done


def test_every_order_is_delivered_exactly_once(finished: DispatchWorld) -> None:
    assert finished.done
    m = finished.metrics()
    assert m.n_delivered == m.n_orders == len(finished.orders)
    deliveries = [e for e in finished.trace if e["event"] == "arrive" and e.get("stop") == "deliver"]
    assert sorted(e["ref"] for e in deliveries) == [o.id for o in finished.orders]


def test_pickup_precedes_delivery_on_the_same_vehicle(finished: DispatchWorld) -> None:
    for o in finished.orders:
        assert o.picked_at is not None and o.delivered_at is not None
        assert o.ready <= o.picked_at <= o.delivered_at
        assert o.vehicle is not None


def test_capacity_is_never_exceeded(finished: DispatchWorld) -> None:
    load: dict[int, int] = defaultdict(int)
    for e in finished.trace:
        if e["event"] == "done" and e["stop"] == "pickup":
            load[e["vehicle"]] += 1
            assert load[e["vehicle"]] <= finished.cfg.capacity
        elif e["event"] == "done" and e["stop"] == "deliver":
            load[e["vehicle"]] -= 1
            assert load[e["vehicle"]] >= 0


def test_event_times_never_go_backwards(finished: DispatchWorld) -> None:
    times = [e["t"] for e in finished.trace]
    assert all(b >= a for a, b in pairwise(times))


def test_vehicles_end_idle_at_a_depot(finished: DispatchWorld) -> None:
    depots = finished.cfg.depots
    for v in finished.vehicles:
        assert not v.plan and not v.committed
        assert any(math.isclose(v.x, dx) and math.isclose(v.y, dy) for dx, dy in depots)


def test_realised_cost_equals_metrics_cost(finished: DispatchWorld) -> None:
    assert math.isclose(finished.realised_cost, finished.metrics().cost)


def test_order_stream_does_not_depend_on_the_policy(tiny_cfg) -> None:
    greedy = play_greedy(tiny_cfg)
    other = DispatchWorld(tiny_cfg)
    policy = NearestPolicy()
    order = other.reset(TEST_SEED)
    while order is not None:
        order = other.act(policy.decide(other, order))
    static = ("arrival", "ready", "due", "x", "y", "depot", "lead_minutes", "service_minutes")
    for a, b in zip(greedy.orders, other.orders, strict=True):
        assert all(getattr(a, f) == getattr(b, f) for f in static)
    assert trace_digest(greedy) != trace_digest(other)


def test_same_seed_gives_identical_digest(tiny_cfg) -> None:
    assert trace_digest(play_greedy(tiny_cfg)) == trace_digest(play_greedy(tiny_cfg))
    assert trace_digest(play_greedy(tiny_cfg, 7)) != trace_digest(play_greedy(tiny_cfg, 8))


def test_travel_noise_streams_differ_per_vehicle(world: DispatchWorld) -> None:
    draws = [float(v.rng.standard_normal()) for v in world.vehicles]
    assert len(set(draws)) == len(draws)


def test_act_without_pending_order_raises(tiny_cfg) -> None:
    w = DispatchWorld(tiny_cfg)
    with pytest.raises(RuntimeError):
        w.act(Assign(0))


def test_vehicle_index_out_of_range_is_rejected(world: DispatchWorld) -> None:
    with pytest.raises(InvalidPlanError):
        world.act(Assign(99))
    with pytest.raises(InvalidPlanError):
        world.act(Assign(-1))


def test_unknown_decision_type_is_rejected(world: DispatchWorld) -> None:
    with pytest.raises(TypeError):
        world.act("vehicle 0")  # type: ignore[arg-type]


def test_options_are_memoised_per_decision(world: DispatchWorld) -> None:
    order = world.pending
    assert order is not None
    assert world.options(order) is world.options(order)


def test_assign_sets_order_fields_and_starts_the_vehicle(world: DispatchWorld) -> None:
    order = world.pending
    assert order is not None
    world.act(Assign(1))
    assert order.vehicle == 1 and order.assigned_at == order.arrival
    v = world.vehicles[1]
    assert v.committed or order.picked_at is not None or order.delivered_at is not None


def _pair(oid: int) -> tuple[Stop, Stop]:
    return (Stop(PICKUP, oid), Stop(DELIVER, oid))


def test_valid_replan_is_accepted(world: DispatchWorld) -> None:
    order = world.pending
    assert order is not None
    routes = {v.id: v.remainder for v in world.vehicles}
    routes[2] = routes[2] + _pair(order.id)
    world.act(Replan(routes))
    assert order.vehicle == 2


def test_replan_missing_pending_order_is_rejected(world: DispatchWorld) -> None:
    routes = {v.id: v.remainder for v in world.vehicles}
    with pytest.raises(InvalidPlanError, match="no delivery stop"):
        world.act(Replan(routes))


def test_replan_must_cover_every_vehicle(world: DispatchWorld) -> None:
    order = world.pending
    assert order is not None
    with pytest.raises(InvalidPlanError, match="every vehicle"):
        world.act(Replan({0: _pair(order.id)}))


def test_replan_rejects_duplicate_and_return_stops(world: DispatchWorld) -> None:
    order = world.pending
    assert order is not None
    routes = {v.id: v.remainder for v in world.vehicles}
    routes[0] = (*_pair(order.id), Stop(DELIVER, order.id))
    with pytest.raises(InvalidPlanError, match="duplicate"):
        world.act(Replan(routes))
    routes[0] = (Stop(RETURN, 0), *_pair(order.id))
    with pytest.raises(InvalidPlanError, match="return stops"):
        world.act(Replan(routes))


def test_replan_rejects_delivery_before_pickup(world: DispatchWorld) -> None:
    order = world.pending
    assert order is not None
    routes = {v.id: v.remainder for v in world.vehicles}
    routes[0] = (Stop(DELIVER, order.id), Stop(PICKUP, order.id))
    with pytest.raises(InvalidPlanError, match="picked up before"):
        world.act(Replan(routes))


def test_replan_rejects_unknown_order_and_capacity_violation(world: DispatchWorld) -> None:
    order = world.pending
    assert order is not None
    routes = {v.id: v.remainder for v in world.vehicles}
    routes[0] = _pair(order.id) + _pair(len(world.orders) - 1)
    with pytest.raises(InvalidPlanError, match="must not appear"):
        world.act(Replan(routes))
    overloaded = tuple(Stop(PICKUP, order.id) for _ in range(1)) + tuple(
        Stop(PICKUP, o.id) for o in world.orders[1 : world.cfg.capacity + 1]
    )
    routes[0] = overloaded + tuple(Stop(DELIVER, s.ref) for s in overloaded)
    with pytest.raises(InvalidPlanError):
        world.act(Replan(routes))


def test_loaded_order_must_stay_on_its_vehicle(tiny_cfg) -> None:
    w = DispatchWorld(tiny_cfg)
    first = w.reset(TEST_SEED)
    assert first is not None
    second = w.act(Assign(0))
    assert second is not None
    v0 = w.vehicles[0]
    routes = {v.id: v.remainder for v in w.vehicles}
    routes[0] = tuple(s for s in routes[0] if s.ref != first.id)
    routes[1] = (*routes[1], Stop(DELIVER, first.id), *_pair(second.id))
    if first.delivered_at is not None or (v0.committed and v0.plan[0] == Stop(DELIVER, first.id)):
        with pytest.raises(InvalidPlanError, match="must not appear"):
            w.act(Replan(routes))
    elif first.id in v0.onboard or (v0.committed and v0.plan[0] == Stop(PICKUP, first.id)):
        with pytest.raises(InvalidPlanError, match="must stay there"):
            w.act(Replan(routes))
    else:
        routes[1] = (*routes[1][:-3], Stop(PICKUP, first.id), Stop(DELIVER, first.id), *_pair(second.id))
        w.act(Replan(routes))
        assert first.vehicle == 1


def test_replay_payload_is_complete(finished: DispatchWorld) -> None:
    replay = finished.replay()
    assert replay["seed"] == TEST_SEED and replay["scenario"] == "tiny"
    assert len(replay["orders"]) == len(finished.orders)
    assert len(replay["vehicles"]) == finished.cfg.n_vehicles
    assert all(len(leg) == 8 for v in replay["vehicles"] for leg in v["legs"])
    assert replay["end_time"] >= max(o["delivered_at"] for o in replay["orders"])


def test_metrics_are_consistent(finished: DispatchWorld) -> None:
    m = finished.metrics()
    assert 0.0 <= m.on_time_rate <= 1.0
    assert 0.0 <= m.vehicle_utilisation <= 1.0
    assert m.late_minutes_total >= m.late_minutes_max >= m.late_minutes_p95 >= 0.0
    assert math.isclose(m.distance_km, sum(v.distance_km for v in finished.vehicles))
    assert m.overtime_minutes == max(0.0, m.makespan_minutes - finished.cfg.shift_minutes)


def test_no_orders_episode_terminates_immediately() -> None:
    cfg = tiny().model_copy(update={"expected_orders": 1e-6})
    w = DispatchWorld(cfg)
    assert w.reset(3) is None
    assert w.done and w.metrics().n_orders == 0 and w.metrics().on_time_rate == 1.0
