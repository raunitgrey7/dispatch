"""Insertion plus local search: a dependency-free operations-research baseline.

At every order arrival the policy first does what greedy does, then improves
the whole fleet plan with two classic neighbourhoods until no move helps or
the move budget is spent:

* relocate: take one not-yet-loaded order out of its route and re-insert it
  at the cheapest position of any vehicle (including its own);
* 2-opt: reverse a segment of one route when that respects pickup-before-
  delivery and capacity.

The search is bounded by a count of insertion evaluations rather than by wall
time, so the same state always yields the same plan. That is what lets the
determinism gate cover this policy.
"""

from __future__ import annotations

from dispatch.policies.base import Policy
from dispatch.sim.demand import Order
from dispatch.sim.features import greedy_choice
from dispatch.sim.plan import DELIVER, PICKUP, Anchor, PlanContext, Route, Stop
from dispatch.sim.world import Decision, DispatchWorld, Replan

EPS = 1e-9


class LocalSearch:
    """Improve a fleet plan in place; see the module docstring for the neighbourhoods."""

    def __init__(self, ctx: PlanContext, anchors: dict[int, Anchor], max_passes: int, max_insertions: int) -> None:
        self.ctx = ctx
        self.anchors = anchors
        self.max_passes = max_passes
        self.max_insertions = max_insertions
        self.insertions_used = 0

    def improve(self, routes: dict[int, list[Stop]]) -> dict[int, list[Stop]]:
        """Run relocate and 2-opt passes until nothing improves or the budget is spent."""
        for _ in range(self.max_passes):
            improved = self._relocate_pass(routes)
            for vid in routes:
                improved = self._two_opt(vid, routes) or improved
            if not improved or self.insertions_used >= self.max_insertions:
                break
        return routes

    def _cost(self, vid: int, route: list[Stop]) -> float:
        return self.ctx.route_cost(self.anchors[vid], tuple(route))

    def _movable(self, routes: dict[int, list[Stop]]) -> list[tuple[int, int]]:
        pairs = [(stop.ref, vid) for vid, route in routes.items() for stop in route if stop.kind == PICKUP]
        return sorted(pairs)

    def _relocate_pass(self, routes: dict[int, list[Stop]]) -> bool:
        improved = False
        for oid, vid in self._movable(routes):
            if self.insertions_used >= self.max_insertions:
                break
            if self._relocate(oid, vid, routes):
                improved = True
        return improved

    def _relocate(self, oid: int, vid: int, routes: dict[int, list[Stop]]) -> bool:
        source = routes[vid]
        reduced = [s for s in source if s.ref != oid]
        gain_remove = self._cost(vid, source) - self._cost(vid, reduced)
        order = self.ctx.orders[oid]
        best_delta, best_target, best_route = -EPS, -1, None
        for target, target_route in routes.items():
            base: Route = tuple(reduced) if target == vid else tuple(target_route)
            self.insertions_used += 1
            ins = self.ctx.best_insertion(target, self.anchors[target], base, order)
            if ins is None:
                continue
            delta = ins.delta_cost - gain_remove
            if delta < best_delta:
                best_delta, best_target, best_route = delta, target, ins.route
        if best_route is None or (best_target == vid and list(best_route) == source):
            return False
        routes[vid] = reduced
        routes[best_target] = list(best_route)
        return True

    def _two_opt(self, vid: int, routes: dict[int, list[Stop]]) -> bool:
        route = routes[vid]
        n = len(route)
        if n < 3:
            return False
        improved = False
        current = self._cost(vid, route)
        for i in range(n - 1):
            for j in range(i + 1, n):
                cand = route[:i] + route[i : j + 1][::-1] + route[j + 1 :]
                if not _precedence_ok(cand):
                    continue
                cost = self._cost(vid, cand)
                if cost < current - EPS:
                    route, current, improved = cand, cost, True
        routes[vid] = route
        return improved


def _precedence_ok(route: list[Stop]) -> bool:
    """Every pickup in the route comes before its delivery."""
    picked: set[int] = set()
    delivered_without_pickup: set[int] = set()
    for stop in route:
        if stop.kind == PICKUP:
            if stop.ref in delivered_without_pickup:
                return False
            picked.add(stop.ref)
        elif stop.kind == DELIVER and stop.ref not in picked:
            delivered_without_pickup.add(stop.ref)
    return True


class LocalSearchPolicy(Policy):
    """Greedy insertion followed by bounded relocate and 2-opt improvement of the fleet plan."""

    name = "local_search"

    def __init__(self, max_passes: int = 3, max_insertions: int = 300) -> None:
        self.max_passes = max_passes
        self.max_insertions = max_insertions

    def decide(self, world: DispatchWorld, order: Order) -> Decision:
        options = world.options(order)
        chosen = greedy_choice(options)
        routes = {v.id: list(v.remainder) for v in world.vehicles}
        insertion = options[chosen]
        assert insertion is not None
        routes[chosen] = list(insertion.route)
        anchors = {v.id: world.anchor(v) for v in world.vehicles}
        search = LocalSearch(world.ctx, anchors, self.max_passes, self.max_insertions)
        improved = search.improve(routes)
        return Replan({vid: tuple(route) for vid, route in improved.items()})
