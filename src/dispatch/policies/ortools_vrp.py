"""Re-optimisation with OR-Tools' routing solver.

At every order arrival the current fleet plan (with the new order inserted
greedily) is handed to OR-Tools as a pickup-and-delivery problem with soft
delivery deadlines: a start node per vehicle at its anchor, a pickup node at
the store and a delivery node at the customer for every order that is not yet
loaded, a delivery node only for parcels already on board (pinned to their
vehicle), and one shared sink so vehicles may end anywhere. Arc cost is road
distance, lateness is a soft upper bound on the time dimension with the
scenario's late weight, and capacity is a load dimension.

Guided local search improves the warm start. The search stops after a fixed
number of solutions rather than a wall-clock limit, which keeps the policy
deterministic while that count is what ends the search. A 5 s time limit
remains as a safety net; when it binds, the plan depends on machine speed (the
benchmark shows it binding in the overloaded scenarios, see
docs/EVALUATION.md). ``fallbacks`` counts solves that returned no solution, in
which case the greedy plan is kept. OR-Tools works in integers, so distances are in
metres and times in tenths of a minute, with the speed factor frozen at the
decision time (the simulator itself uses time-dependent speeds).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from dispatch.policies.base import Policy
from dispatch.sim.demand import Order
from dispatch.sim.features import greedy_choice
from dispatch.sim.plan import PICKUP, Anchor, Route, Stop
from dispatch.sim.world import Decision, DispatchWorld, Replan

try:
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2

    ORTOOLS_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only where ortools is missing
    ORTOOLS_AVAILABLE = False

METRES_PER_KM = 1000
TIME_UNITS_PER_MINUTE = 10
HORIZON_UNITS = 10_000 * TIME_UNITS_PER_MINUTE


@dataclass(slots=True)
class _Node:
    x: float
    y: float
    service_units: int
    stop: Stop | None
    ready_units: int = 0
    due_units: int | None = None
    only_vehicle: int | None = None


class _ModelData:
    """Nodes and index bookkeeping for one solve."""

    def __init__(self, world: DispatchWorld, routes: dict[int, Route]) -> None:
        cfg = world.cfg
        self.nodes: list[_Node] = [_Node(0.0, 0.0, 0, None)]
        self.starts: list[int] = []
        self.anchors: dict[int, Anchor] = {}
        self.pairs: list[tuple[int, int]] = []
        self.initial: list[list[int]] = []
        pickup_service = round(cfg.pickup_service_minutes * TIME_UNITS_PER_MINUTE)
        delivery_service = round(cfg.delivery_service_mean_minutes * TIME_UNITS_PER_MINUTE)
        for v in world.vehicles:
            anchor = world.anchor(v)
            self.anchors[v.id] = anchor
            self.starts.append(len(self.nodes))
            self.nodes.append(_Node(anchor.x, anchor.y, 0, None))
        for v in world.vehicles:
            route_nodes: list[int] = []
            pickups: dict[int, int] = {}
            for stop in routes[v.id]:
                order = world.orders[stop.ref]
                idx = len(self.nodes)
                if stop.kind == PICKUP:
                    sx, sy = cfg.depots[order.depot]
                    ready = math.ceil(order.ready * TIME_UNITS_PER_MINUTE)
                    self.nodes.append(_Node(sx, sy, pickup_service, stop, ready_units=ready))
                    pickups[order.id] = idx
                else:
                    only = None if order.id in pickups else v.id
                    due = math.floor(order.due * TIME_UNITS_PER_MINUTE)
                    self.nodes.append(_Node(order.x, order.y, delivery_service, stop, due_units=due, only_vehicle=only))
                    if order.id in pickups:
                        self.pairs.append((pickups[order.id], idx))
                route_nodes.append(idx)
            self.initial.append(route_nodes)


def _transit_matrices(world: DispatchWorld, data: _ModelData) -> tuple[list[list[int]], list[list[int]]]:
    """Integer distance (metres, weighted) and time (tenths of a minute, with service) matrices.

    Row ``a`` of the time matrix includes the service time at ``a``, the usual
    way to model service in a transit callback. The sink (node 0) is free to
    reach so that vehicles may end wherever their last stop is.
    """
    cfg = world.cfg
    travel = world.travel
    xs = np.array([n.x for n in data.nodes])
    ys = np.array([n.y for n in data.nodes])
    km = travel.circuity * np.hypot(xs[:, None] - xs[None, :], ys[:, None] - ys[None, :])
    km[0, :] = 0.0
    km[:, 0] = 0.0
    minutes = km / (travel.speed_kmh * travel.speed_factor(world.now)) * 60.0
    service = np.array([n.service_units for n in data.nodes])[:, None]
    distance = np.rint(cfg.weights.distance_per_km * km * METRES_PER_KM).astype(np.int64)
    time = (np.rint(minutes * TIME_UNITS_PER_MINUTE).astype(np.int64) + service).astype(np.int64)
    return distance.tolist(), time.tolist()


class ORToolsPolicy(Policy):
    """Warm-started guided local search over the fleet plan at every arrival."""

    name = "ortools"

    def __init__(self, solution_limit: int = 50, time_limit_seconds: float = 5.0) -> None:
        if not ORTOOLS_AVAILABLE:
            raise RuntimeError("ortools is not installed")
        self.solution_limit = solution_limit
        self.time_limit_seconds = time_limit_seconds
        self.solves = 0
        self.fallbacks = 0

    def decide(self, world: DispatchWorld, order: Order) -> Decision:
        options = world.options(order)
        chosen = greedy_choice(options)
        insertion = options[chosen]
        assert insertion is not None
        routes = {v.id: v.remainder for v in world.vehicles}
        routes[chosen] = insertion.route
        solved = self._solve(world, routes)
        self.solves += 1
        if solved is None:
            self.fallbacks += 1
            return Replan(routes)
        return Replan(solved)

    def _solve(self, world: DispatchWorld, routes: dict[int, Route]) -> dict[int, Route] | None:
        data = _ModelData(world, routes)
        n_vehicles = len(world.vehicles)
        manager = pywrapcp.RoutingIndexManager(len(data.nodes), n_vehicles, data.starts, [0] * n_vehicles)
        routing = pywrapcp.RoutingModel(manager)
        self._add_costs(world, data, manager, routing)
        params = pywrapcp.DefaultRoutingSearchParameters()
        params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
        params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
        params.solution_limit = self.solution_limit
        params.time_limit.FromMilliseconds(int(self.time_limit_seconds * 1000))
        routing.CloseModelWithParameters(params)
        initial_routes = [[manager.NodeToIndex(node) for node in route] for route in data.initial]
        initial = routing.ReadAssignmentFromRoutes(initial_routes, True)
        solution = (
            routing.SolveFromAssignmentWithParameters(initial, params)
            if initial is not None
            else routing.SolveWithParameters(params)
        )
        if solution is None:
            return None
        return self._extract(world, data, manager, routing, solution)

    def _add_costs(
        self,
        world: DispatchWorld,
        data: _ModelData,
        manager: pywrapcp.RoutingIndexManager,
        routing: pywrapcp.RoutingModel,
    ) -> None:
        cfg = world.cfg
        distance_matrix, time_matrix = _transit_matrices(world, data)
        routing.SetArcCostEvaluatorOfAllVehicles(routing.RegisterTransitMatrix(distance_matrix))
        time_index = routing.RegisterTransitMatrix(time_matrix)
        routing.AddDimension(time_index, HORIZON_UNITS, HORIZON_UNITS, False, "Time")
        demands = [0 if n.stop is None else (1 if n.stop.kind == PICKUP else -1) for n in data.nodes]
        demand_index = routing.RegisterUnaryTransitVector(demands)
        routing.AddDimensionWithVehicleCapacity(demand_index, 0, [cfg.capacity] * len(world.vehicles), False, "Load")
        late_penalty = max(1, round(cfg.weights.late_per_minute * METRES_PER_KM / TIME_UNITS_PER_MINUTE))
        self._constrain_nodes(data, manager, routing, late_penalty)

    @staticmethod
    def _constrain_nodes(
        data: _ModelData,
        manager: pywrapcp.RoutingIndexManager,
        routing: pywrapcp.RoutingModel,
        late_penalty: int,
    ) -> None:
        time_dim = routing.GetDimensionOrDie("Time")
        load_dim = routing.GetDimensionOrDie("Load")
        for vid, anchor in data.anchors.items():
            start = routing.Start(vid)
            t0 = round(anchor.time * TIME_UNITS_PER_MINUTE)
            time_dim.CumulVar(start).SetRange(t0, t0)
            load_dim.CumulVar(start).SetRange(anchor.load, anchor.load)
        for node_id, node in enumerate(data.nodes):
            if node.stop is None:
                continue
            index = manager.NodeToIndex(node_id)
            if node.stop.kind == PICKUP:
                time_dim.CumulVar(index).SetRange(node.ready_units, HORIZON_UNITS)
            elif node.due_units is not None:
                time_dim.SetCumulVarSoftUpperBound(index, node.due_units, late_penalty)
            if node.only_vehicle is not None:
                routing.VehicleVar(index).SetValues([node.only_vehicle])
        solver = routing.solver()
        for p_node, d_node in data.pairs:
            p_index, d_index = manager.NodeToIndex(p_node), manager.NodeToIndex(d_node)
            routing.AddPickupAndDelivery(p_index, d_index)
            solver.Add(routing.VehicleVar(p_index) == routing.VehicleVar(d_index))
            solver.Add(time_dim.CumulVar(p_index) <= time_dim.CumulVar(d_index))

    @staticmethod
    def _extract(
        world: DispatchWorld,
        data: _ModelData,
        manager: pywrapcp.RoutingIndexManager,
        routing: pywrapcp.RoutingModel,
        solution: pywrapcp.Assignment,
    ) -> dict[int, Route]:
        result: dict[int, Route] = {}
        for v in world.vehicles:
            stops: list[Stop] = []
            index = solution.Value(routing.NextVar(routing.Start(v.id)))
            while not routing.IsEnd(index):
                stop = data.nodes[manager.IndexToNode(index)].stop
                if stop is not None:
                    stops.append(stop)
                index = solution.Value(routing.NextVar(index))
            result[v.id] = tuple(stops)
        return result
