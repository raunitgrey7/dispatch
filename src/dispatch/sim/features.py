"""The observation a policy sees when an order arrives.

Per vehicle, the features describe what taking the order would cost that
vehicle (cheapest-insertion deltas, resulting slack and workload) and where the
vehicle stands (load, pending pickups, distance to the store and customer,
idle or busy). Global features describe the time of day and the system load.
The greedy policy reads one column of this table (``delta_cost``); the learned
agent reads all of it. Sharing the table keeps the comparison about decision
quality rather than information access.
"""

from __future__ import annotations

import math

import numpy as np

from dispatch.sim.demand import Order
from dispatch.sim.plan import PICKUP, Insertion
from dispatch.sim.world import DispatchWorld

N_VEHICLE_FEATURES = 14
N_GLOBAL_FEATURES = 8
VEHICLE_FEATURE_NAMES = (
    "delta_distance",
    "delta_late",
    "delta_cost",
    "slack_hours",
    "workload_hours",
    "stops",
    "load",
    "pending_pickups",
    "dist_to_store",
    "dist_to_customer",
    "idle",
    "at_depot",
    "hours_until_free",
    "is_greedy_choice",
)
GLOBAL_FEATURE_NAMES = (
    "time_of_shift",
    "time_to_cutoff",
    "arrived_fraction",
    "system_load",
    "lead_hours",
    "store_to_customer",
    "customer_x",
    "customer_y",
)


def observation_size(n_vehicles: int) -> int:
    """Length of the flat observation vector for a fleet of ``n_vehicles``."""
    return n_vehicles * N_VEHICLE_FEATURES + N_GLOBAL_FEATURES


def greedy_choice(options: list[Insertion | None]) -> int:
    """Index of the cheapest feasible insertion; the first one wins ties."""
    best, best_cost = -1, math.inf
    for i, ins in enumerate(options):
        if ins is not None and ins.delta_cost < best_cost - 1e-12:
            best, best_cost = i, ins.delta_cost
    if best < 0:
        raise ValueError("no vehicle can take the order")
    return best


def action_mask(options: list[Insertion | None]) -> np.ndarray:
    """One for every vehicle that can take the order within capacity."""
    return np.array([ins is not None for ins in options], dtype=np.int8)


def global_features(world: DispatchWorld, order: Order) -> np.ndarray:
    """Time of day, system load and the order itself, all roughly in [0, 1]."""
    cfg = world.cfg
    open_orders = sum(1 for o in world.orders if o.vehicle is not None and o.delivered_at is None) + 1
    dx, dy = cfg.depots[order.depot]
    return np.array(
        [
            world.now / cfg.shift_minutes,
            max(0.0, cfg.order_cutoff_minutes - world.now) / cfg.shift_minutes,
            world.n_arrived / cfg.expected_orders,
            open_orders / (cfg.n_vehicles * cfg.capacity),
            order.lead_minutes / 120.0,
            math.hypot(dx - order.x, dy - order.y) / cfg.area_km,
            order.x / cfg.area_km,
            order.y / cfg.area_km,
        ],
        dtype=np.float32,
    )


def vehicle_features(world: DispatchWorld, order: Order, options: list[Insertion | None]) -> np.ndarray:
    """One row per vehicle; rows for vehicles that cannot take the order are zero."""
    cfg = world.cfg
    area = cfg.area_km
    rows = np.zeros((cfg.n_vehicles, N_VEHICLE_FEATURES), dtype=np.float32)
    best = greedy_choice(options)
    store = cfg.depots[order.depot]
    for v, ins in zip(world.vehicles, options, strict=True):
        if ins is None:
            continue
        anchor = world.anchor(v)
        remainder = v.remainder
        pending = sum(1 for s in remainder if s.kind == PICKUP)
        at_depot = any(math.hypot(anchor.x - px, anchor.y - py) < 1e-9 for px, py in cfg.depots)
        rows[v.id] = (
            ins.delta_distance / area,
            ins.delta_late / 60.0,
            ins.delta_cost / area,
            (order.due - ins.planned_delivery) / 60.0,
            (ins.end_time - world.now) / 60.0,
            len(remainder) / (2.0 * cfg.capacity),
            anchor.load / cfg.capacity,
            pending / cfg.capacity,
            math.hypot(anchor.x - store[0], anchor.y - store[1]) / area,
            math.hypot(anchor.x - order.x, anchor.y - order.y) / area,
            1.0 if not v.plan else 0.0,
            1.0 if at_depot else 0.0,
            (anchor.time - world.now) / 60.0,
            1.0 if v.id == best else 0.0,
        )
    return rows


def observation(world: DispatchWorld, order: Order, options: list[Insertion | None]) -> np.ndarray:
    """Flat float32 vector: vehicle rows first, then the global features."""
    rows = vehicle_features(world, order, options)
    return np.concatenate([rows.ravel(), global_features(world, order)])
