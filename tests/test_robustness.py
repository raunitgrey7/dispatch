"""Adversarial and stress cases: cheating plans, overload, degenerate fleets."""

from __future__ import annotations

import pytest

from dispatch.config import tiny
from dispatch.eval.runner import run_episode
from dispatch.policies.base import Policy
from dispatch.policies.greedy import GreedyPolicy
from dispatch.policies.local_search import LocalSearchPolicy
from dispatch.sim.plan import DELIVER, PICKUP, Stop
from dispatch.sim.world import Assign, DispatchWorld, InvalidPlanError, Replan


class CheatingPolicy(Policy):
    """Drops every other order from the plan to save distance."""

    name = "cheat"

    def decide(self, world, order):
        routes = {v.id: () for v in world.vehicles}
        routes[0] = (Stop(PICKUP, order.id), Stop(DELIVER, order.id))
        return Replan(routes)


class OutOfRangePolicy(Policy):
    name = "oob"

    def decide(self, world, order):
        return Assign(len(world.vehicles))


def test_cheating_plan_is_rejected_once_orders_exist() -> None:
    w = DispatchWorld(tiny())
    policy = CheatingPolicy()
    order = w.reset(1000)
    with pytest.raises(InvalidPlanError, match=r"no delivery stop|must not appear"):
        while order is not None:
            order = w.act(policy.decide(w, order))
    assert not w.done


def test_out_of_range_vehicle_is_rejected() -> None:
    with pytest.raises(InvalidPlanError):
        run_episode(tiny(), OutOfRangePolicy(), 1000)


def test_overloaded_world_still_delivers_everything() -> None:
    cfg = tiny().model_copy(update={"expected_orders": 120.0, "n_vehicles": 2, "capacity": 3})
    result, _ = run_episode(cfg, GreedyPolicy(), 1000)
    assert result.metrics.n_delivered == result.metrics.n_orders > 60
    assert result.metrics.on_time_rate < 0.9
    assert result.metrics.overtime_minutes > 0.0


def test_single_vehicle_unit_capacity() -> None:
    cfg = tiny().model_copy(update={"n_vehicles": 1, "capacity": 1, "expected_orders": 8.0})
    result, world = run_episode(cfg, LocalSearchPolicy(), 1000)
    assert result.metrics.n_delivered == result.metrics.n_orders
    for o in world.orders:
        assert o.vehicle == 0


def test_zero_noise_world_is_exactly_planned() -> None:
    cfg = tiny().model_copy(update={"travel_noise_sigma": 0.0})
    a, _ = run_episode(cfg, GreedyPolicy(), 1000)
    b, _ = run_episode(cfg, GreedyPolicy(), 1000)
    assert a.digest == b.digest


def test_many_depots_round_robin_homes() -> None:
    depots = tuple((1.0 + i, 1.0 + i) for i in range(5))
    cfg = tiny().model_copy(update={"depots": depots, "n_vehicles": 7})
    w = DispatchWorld(cfg)
    w.reset(1)
    assert [v.home for v in w.vehicles] == [0, 1, 2, 3, 4, 0, 1]
