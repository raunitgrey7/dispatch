"""Build policies by name.

The registry is the only place that knows about optional dependencies: the
OR-Tools policy appears only when ``ortools`` imports, the PPO policy only when
a checkpoint exists. Everything above this layer works from the list of names.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from dispatch.policies.base import Policy
from dispatch.policies.greedy import GreedyPolicy, NearestPolicy
from dispatch.policies.local_search import LocalSearchPolicy

POLICY_NAMES: tuple[str, ...] = ("nearest", "greedy", "local_search", "ortools", "ppo")
POLICY_DESCRIPTIONS: dict[str, str] = {
    "nearest": "Nearest vehicle takes the order and appends it to its route.",
    "greedy": "Cheapest insertion over all vehicles (distance plus lateness).",
    "local_search": "Greedy insertion, then relocate and 2-opt over the whole fleet plan.",
    "ortools": "Greedy insertion, then OR-Tools guided local search (pickup and delivery with soft deadlines).",
    "ppo": "Learned assignment: PPO-trained actor-critic warm-started from the greedy rule.",
}


def ortools_available() -> bool:
    """True when the ortools wheel is installed."""
    try:
        from dispatch.policies.ortools_vrp import ORTOOLS_AVAILABLE
    except ImportError:  # pragma: no cover
        return False
    return ORTOOLS_AVAILABLE


def ppo_available(checkpoint: Path | None = None) -> bool:
    """True when a PPO checkpoint can be found."""
    from dispatch.policies.ppo import default_checkpoint_path

    return (checkpoint or default_checkpoint_path()).exists()


def available_policies(checkpoint: Path | None = None) -> list[str]:
    """Names that ``make_policy`` can build in this environment, in canonical order."""
    names = ["nearest", "greedy", "local_search"]
    if ortools_available():
        names.append("ortools")
    if ppo_available(checkpoint):
        names.append("ppo")
    return names


def make_policy(name: str, checkpoint: Path | None = None) -> Policy:
    """Instantiate a policy; raises ``KeyError`` for unknown names."""
    builders: dict[str, Callable[[], Policy]] = {
        "nearest": NearestPolicy,
        "greedy": GreedyPolicy,
        "local_search": LocalSearchPolicy,
        "ortools": _make_ortools,
        "ppo": lambda: _make_ppo(checkpoint),
    }
    if name not in builders:
        raise KeyError(f"unknown policy {name!r}; known: {list(POLICY_NAMES)}")
    return builders[name]()


def _make_ortools() -> Policy:
    from dispatch.policies.ortools_vrp import ORToolsPolicy

    return ORToolsPolicy()


def _make_ppo(checkpoint: Path | None) -> Policy:
    from dispatch.policies.ppo import PPOPolicy

    return PPOPolicy(checkpoint=checkpoint)
