"""dispatch: reinforcement learning against optimisation for last-mile fleet dispatch.

The package is organised as four layers that only depend downwards:

* ``dispatch.sim``: a seeded discrete-event simulator of a same-day delivery
  operation plus a Gymnasium environment on top of it.
* ``dispatch.policies``: dispatch policies that share one interface (greedy,
  local search, OR-Tools, PPO).
* ``dispatch.eval``: fixed-seed episode runner, paired statistics, determinism
  gate and what-if scenario sweeps.
* ``dispatch.api``: FastAPI service and the static dashboard.

Every random draw in the package goes through an explicit seed so that any
number printed by the benchmark can be reproduced with one command.
"""

__version__ = "0.1.0"
