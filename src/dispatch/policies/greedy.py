"""Myopic baselines.

``GreedyPolicy`` is the standard industry heuristic: give the order to the
vehicle whose cheapest insertion increases planned cost (distance plus
lateness) the least. ``NearestPolicy`` is the naive dispatcher that gives the
order to the closest vehicle and appends it to the end of that vehicle's
route; it exists to show what the planning in the other policies is worth.
"""

from __future__ import annotations

import math

from dispatch.policies.base import Policy
from dispatch.sim.demand import Order
from dispatch.sim.features import greedy_choice
from dispatch.sim.plan import DELIVER, PICKUP, Stop
from dispatch.sim.world import Assign, Decision, DispatchWorld, Replan


class GreedyPolicy(Policy):
    """Cheapest insertion over all vehicles."""

    name = "greedy"

    def decide(self, world: DispatchWorld, order: Order) -> Decision:
        return Assign(greedy_choice(world.options(order)))


class NearestPolicy(Policy):
    """Nearest vehicle (by its next free position) takes the order, first come first served."""

    name = "nearest"

    def decide(self, world: DispatchWorld, order: Order) -> Decision:
        store = world.cfg.depots[order.depot]
        best, best_d = -1, math.inf
        routes = {}
        for v in world.vehicles:
            anchor = world.anchor(v)
            routes[v.id] = v.remainder
            d = math.hypot(anchor.x - store[0], anchor.y - store[1])
            if d < best_d:
                best, best_d = v.id, d
        routes[best] = routes[best] + (Stop(PICKUP, order.id), Stop(DELIVER, order.id))
        if not world.ctx.evaluate(world.anchor(world.vehicles[best]), routes[best]).feasible:
            return Assign(greedy_choice(world.options(order)))
        return Replan(routes)
