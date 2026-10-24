"""Benchmark harness: evaluate every policy on every scenario and write the results.

``run_benchmark`` is the only producer of the numbers in the README. It runs
the fixed evaluation seeds for each (scenario, policy), summarises every
metric with a bootstrap interval, computes paired comparisons against the
greedy baseline, runs the determinism gate for every policy and writes
``results.json`` plus a Markdown table. The JSON records the exact command,
seeds, git commit and library versions so that any figure can be re-derived.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dispatch import __version__
from dispatch.config import build_scenarios
from dispatch.eval.determinism import determinism_gate
from dispatch.eval.paired import bootstrap_mean_ci, paired_comparison
from dispatch.eval.runner import EpisodeResult
from dispatch.eval.sweep import evaluation_seeds, sweep
from dispatch.policies import available_policies

BASELINE_POLICY = "greedy"
SUMMARY_METRICS = (
    "cost",
    "on_time_rate",
    "late_minutes_total",
    "late_minutes_p95",
    "distance_km",
    "vehicle_utilisation",
    "overtime_minutes",
)
PAIRED_METRICS = ("cost", "on_time_rate", "late_minutes_total", "distance_km")


@dataclass(slots=True)
class BenchConfig:
    """What to run and where to write it."""

    scenarios: list[str] = field(default_factory=lambda: list(build_scenarios()))
    policies: list[str] = field(default_factory=available_policies)
    n_seeds: int = 30
    first_seed: int = 1000
    jobs: int = 2
    out_dir: Path = Path("benchmarks")
    determinism_seed: int = 1000
    mode: str = "full"


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _versions() -> dict[str, str]:
    import numpy
    import torch

    versions = {
        "python": platform.python_version(),
        "dispatch": __version__,
        "numpy": numpy.__version__,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    try:
        import ortools

        versions["ortools"] = ortools.__version__
    except ImportError:  # pragma: no cover
        versions["ortools"] = "not installed"
    return versions


def summarise(results: list[EpisodeResult]) -> dict[str, dict[str, dict[str, Any]]]:
    """Per scenario and policy: mean and 95 percent bootstrap interval of each metric."""
    grouped: dict[tuple[str, str], list[EpisodeResult]] = defaultdict(list)
    for r in results:
        grouped[(r.scenario, r.policy)].append(r)
    summary: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for (scenario, policy), runs in sorted(grouped.items()):
        entry: dict[str, Any] = {"n_episodes": len(runs)}
        for metric in SUMMARY_METRICS:
            values = [getattr(r.metrics, metric) for r in runs]
            low, high = bootstrap_mean_ci(values, seed=0)
            entry[metric] = {"mean": sum(values) / len(values), "ci_low": low, "ci_high": high}
        entry["decision_ms_mean"] = sum(r.decision_ms_mean for r in runs) / len(runs)
        entry["decision_ms_max"] = max(r.decision_ms_max for r in runs)
        entry["episode_seconds_mean"] = sum(r.wall_seconds for r in runs) / len(runs)
        summary[scenario][policy] = entry
    return dict(summary)


def paired_against_baseline(results: list[EpisodeResult], baseline: str = BASELINE_POLICY) -> dict[str, Any]:
    """Paired comparison of every policy against the baseline, per scenario and metric."""
    by_key: dict[tuple[str, str], dict[int, EpisodeResult]] = defaultdict(dict)
    for r in results:
        by_key[(r.scenario, r.policy)][r.seed] = r
    paired: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for (scenario, policy), runs in sorted(by_key.items()):
        base = by_key.get((scenario, baseline))
        if policy == baseline or not base:
            continue
        seeds = sorted(set(runs) & set(base))
        per_metric: dict[str, Any] = {}
        for metric in PAIRED_METRICS:
            a = [getattr(runs[s].metrics, metric) for s in seeds]
            b = [getattr(base[s].metrics, metric) for s in seeds]
            per_metric[metric] = paired_comparison(a, b, seed=0).as_dict()
        paired[scenario][policy] = per_metric
    return dict(paired)


def run_benchmark(cfg: BenchConfig, command: str = "") -> dict[str, Any]:
    """Run everything and write ``results.json`` and ``results.md`` into ``cfg.out_dir``."""
    started = time.perf_counter()
    seeds = evaluation_seeds(cfg.n_seeds, cfg.first_seed)
    results = sweep(cfg.scenarios, cfg.policies, seeds, jobs=cfg.jobs)
    determinism = {
        policy: determinism_gate(cfg.scenarios[0], policy, cfg.determinism_seed).as_dict() for policy in cfg.policies
    }
    scenarios = build_scenarios()
    payload: dict[str, Any] = {
        "meta": {
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "command": command or " ".join(sys.argv),
            "mode": cfg.mode,
            "git_commit": _git_commit(),
            "versions": _versions(),
            "seeds": seeds,
            "jobs": cfg.jobs,
            "baseline_policy": BASELINE_POLICY,
            "wall_seconds": 0.0,
        },
        "scenarios": {name: scenarios[name].model_dump() for name in cfg.scenarios if name in scenarios},
        "policies": list(cfg.policies),
        "summary": summarise(results),
        "paired": paired_against_baseline(results),
        "determinism": determinism,
        "episodes": [r.as_dict() for r in results],
    }
    payload["meta"]["wall_seconds"] = time.perf_counter() - started
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    (cfg.out_dir / "results.json").write_text(json.dumps(payload, indent=2))
    from dispatch.bench.report import render_markdown

    (cfg.out_dir / "results.md").write_text(render_markdown(payload))
    return payload
