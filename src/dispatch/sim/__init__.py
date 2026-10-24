"""Seeded discrete-event simulator of a same-day delivery operation.

Modules:

* ``travel``: road distance and time-dependent, noisy travel times.
* ``demand``: the stochastic order stream (arrival process, locations, promises).
* ``plan``: routes, schedule evaluation and cheapest insertion.
* ``world``: the event loop, vehicle state machine, decisions and metrics.
* ``features``: the observation a learned or greedy policy sees at a decision.
* ``env``: the Gymnasium wrapper around the world.
"""

from dispatch.sim.env import DispatchEnv
from dispatch.sim.world import Assign, DispatchWorld, InvalidPlanError, Replan

__all__ = ["Assign", "DispatchEnv", "DispatchWorld", "InvalidPlanError", "Replan"]
