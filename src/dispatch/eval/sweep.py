"""Run many (scenario, policy, seed) episodes, optionally across processes.

Worker processes are started with the ``spawn`` method so that each one
imports the package afresh; policies are cached per process because building
the PPO policy means loading a checkpoint. Results come back in a canonical
order regardless of how many workers ran, so the output is independent of the
degree of parallelism.
"""

from __future__ import annotations

import multiprocessing as mp
from collections.abc import Iterable, Sequence

from dispatch.config import get_scenario
from dispatch.eval.runner import EpisodeResult, run_episode
from dispatch.policies import make_policy
from dispatch.policies.base import Policy

_POLICY_CACHE: dict[str, Policy] = {}


def _cached_policy(name: str) -> Policy:
    policy = _POLICY_CACHE.get(name)
    if policy is None:
        policy = make_policy(name)
        _POLICY_CACHE[name] = policy
    return policy


def run_task(task: tuple[str, str, int]) -> EpisodeResult:
    """Run one (scenario, policy, seed) episode; module-level so it can be pickled."""
    scenario, policy, seed = task
    result, _ = run_episode(get_scenario(scenario), _cached_policy(policy), seed)
    return result


def evaluation_seeds(n: int, first: int = 1000) -> list[int]:
    """The fixed evaluation seeds: consecutive integers starting at ``first``."""
    return list(range(first, first + n))


def sweep(
    scenarios: Sequence[str],
    policies: Sequence[str],
    seeds: Iterable[int],
    jobs: int = 1,
) -> list[EpisodeResult]:
    """Evaluate every policy on every scenario and seed; results in canonical order."""
    seed_list = list(seeds)
    tasks = [(s, p, seed) for s in scenarios for p in policies for seed in seed_list]
    if jobs <= 1 or len(tasks) <= 1:
        return [run_task(t) for t in tasks]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(jobs, len(tasks))) as pool:
        results = pool.map(run_task, tasks, chunksize=1)
    return results
