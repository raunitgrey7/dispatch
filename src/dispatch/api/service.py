"""Application logic behind the endpoints: run episodes, keep replays, compare policies.

The service is synchronous and holds a bounded in-memory store of finished
episodes (the replay payload of a 200-order episode is a few hundred
kilobytes, so the store caps at one hundred). Policies are built once per
name and reused; they are stateless between episodes by contract.
"""

from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from typing import Any

from dispatch.api.schemas import Overrides
from dispatch.config import ScenarioConfig, get_scenario
from dispatch.eval.paired import paired_comparison
from dispatch.eval.runner import EpisodeResult, run_episode
from dispatch.policies import POLICY_NAMES, available_policies, make_policy
from dispatch.policies.base import Policy

COMPARE_METRICS = ("cost", "on_time_rate", "late_minutes_total", "distance_km", "vehicle_utilisation")


class UnknownNameError(KeyError):
    """A scenario or policy name the service does not know."""


class EpisodeStore:
    """Thread-safe LRU of finished episodes keyed by id."""

    def __init__(self, capacity: int = 100) -> None:
        self.capacity = capacity
        self._items: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def put(self, item: dict[str, Any]) -> str:
        episode_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._items[episode_id] = item
            while len(self._items) > self.capacity:
                self._items.popitem(last=False)
        return episode_id

    def get(self, episode_id: str) -> dict[str, Any] | None:
        with self._lock:
            item = self._items.get(episode_id)
            if item is not None:
                self._items.move_to_end(episode_id)
            return item

    def __len__(self) -> int:
        return len(self._items)


class DispatchService:
    """Everything the API does, without HTTP."""

    def __init__(self) -> None:
        self.store = EpisodeStore()
        self._policies: dict[str, Policy] = {}
        self._lock = threading.Lock()

    def scenario(self, name: str, overrides: Overrides | None = None) -> ScenarioConfig:
        """Resolve a scenario name plus optional what-if overrides into a config."""
        try:
            base = get_scenario(name)
        except KeyError as exc:
            raise UnknownNameError(f"unknown scenario {name!r}") from exc
        if overrides is None:
            return base
        return ScenarioConfig.model_validate(overrides.apply(base.model_dump()))

    def policy(self, name: str) -> Policy:
        """Build (once) and return a policy by name."""
        if name not in POLICY_NAMES:
            raise UnknownNameError(f"unknown policy {name!r}")
        if name not in available_policies():
            raise UnknownNameError(f"policy {name!r} is not available in this environment")
        with self._lock:
            if name not in self._policies:
                self._policies[name] = make_policy(name)
            return self._policies[name]

    def run(
        self, scenario: str, policy: str, seed: int, overrides: Overrides | None = None
    ) -> tuple[str, EpisodeResult]:
        """Run one episode, keep its replay, return the store id and the result."""
        cfg = self.scenario(scenario, overrides)
        pol = self.policy(policy)
        with self._lock:
            result, world = run_episode(cfg, pol, seed)
        episode_id = self.store.put({"result": result.as_dict(), "replay": world.replay()})
        return episode_id, result

    def compare(
        self, scenario: str, policy_a: str, policy_b: str, seeds: list[int], overrides: Overrides | None = None
    ) -> dict[str, Any]:
        """Paired comparison of two policies on identical seeds."""
        cfg = self.scenario(scenario, overrides)
        runs: dict[str, list[EpisodeResult]] = {}
        for name in (policy_a, policy_b):
            pol = self.policy(name)
            with self._lock:
                runs[name] = [run_episode(cfg, pol, seed)[0] for seed in seeds]
        paired = {
            metric: paired_comparison(
                [getattr(r.metrics, metric) for r in runs[policy_a]],
                [getattr(r.metrics, metric) for r in runs[policy_b]],
                seed=0,
            ).as_dict()
            for metric in COMPARE_METRICS
        }
        per_seed = {
            name: [{"seed": r.seed, **{m: getattr(r.metrics, m) for m in COMPARE_METRICS}} for r in results]
            for name, results in runs.items()
        }
        return {"paired": paired, "per_seed": per_seed}

    def what_if(self, policy: str, scenarios: list[str], seeds: list[int]) -> dict[str, dict[str, float]]:
        """Mean metrics of one policy across scenarios."""
        pol = self.policy(policy)
        out: dict[str, dict[str, float]] = {}
        for name in scenarios:
            cfg = self.scenario(name)
            with self._lock:
                results = [run_episode(cfg, pol, seed)[0] for seed in seeds]
            out[name] = {
                metric: sum(getattr(r.metrics, metric) for r in results) / len(results) for metric in COMPARE_METRICS
            }
        return out
