"""The policy interface shared by heuristics, solvers and the learned agent."""

from __future__ import annotations

import abc
from typing import ClassVar

from dispatch.sim.demand import Order
from dispatch.sim.world import Decision, DispatchWorld


class Policy(abc.ABC):
    """A dispatcher: sees the world and the arriving order, returns a decision."""

    name: ClassVar[str] = "base"

    def reset(self, world: DispatchWorld) -> None:  # noqa: B027 - optional hook, a no-op by default
        """Hook called once per episode after the world has been reset."""

    @abc.abstractmethod
    def decide(self, world: DispatchWorld, order: Order) -> Decision:
        """Return an ``Assign`` or a ``Replan`` for the pending ``order``."""
