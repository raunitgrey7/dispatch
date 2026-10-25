"""Quality gate: compare ``results.json`` against explicit thresholds and exit non-zero on failure.

Thresholds live in ``benchmarks/thresholds.json`` keyed by benchmark mode
(``full`` for the local benchmark, ``quick`` for CI). Per scenario and policy
a rule set has ``min`` and ``max`` bounds on metric means and ``paired_max``
bounds on fields of the paired comparison against greedy. Two forms are used:
``"cost.ci_high": 0.0`` demands that the whole interval lies below zero (the
policy is significantly cheaper than greedy), and ``"cost.ci_low": 0.0``
demands that the interval does not lie entirely above zero (the policy is not
significantly more expensive than greedy, a non-inferiority guard).
Every check prints its observed value next to its threshold, so a failing CI
run says what moved.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _get(d: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        d = d[key]
    return d


def evaluate_gate(results: dict[str, Any], thresholds: dict[str, Any]) -> list[tuple[str, bool, str]]:
    """Return (check name, passed, detail) triples."""
    checks: list[tuple[str, bool, str]] = []
    if thresholds.get("determinism_all_pass"):
        for policy, report in results["determinism"].items():
            checks.append(
                (f"determinism[{policy}]", bool(report["passed"]), f"{len(set(report['digests']))} digest(s)")
            )
    for scenario, per_policy in thresholds.get("scenarios", {}).items():
        for policy, rules in per_policy.items():
            summary = results["summary"].get(scenario, {}).get(policy)
            if summary is None:
                checks.append((f"{scenario}/{policy}", False, "missing from results"))
                continue
            checks.extend(_policy_checks(scenario, policy, rules, summary, results["paired"].get(scenario, {})))
    for policy, limit in thresholds.get("decision_ms_mean_max", {}).items():
        for scenario, per_policy in results["summary"].items():
            if policy in per_policy:
                value = per_policy[policy]["decision_ms_mean"]
                checks.append((f"{scenario}/{policy} ms/decision", value <= limit, f"{value:.2f} <= {limit}"))
    return checks


def _policy_checks(
    scenario: str, policy: str, rules: dict[str, Any], summary: dict[str, Any], paired: dict[str, Any]
) -> list[tuple[str, bool, str]]:
    """Rules: ``min``/``max`` on metric means, ``paired_max`` on ``metric.field`` of the paired comparison."""
    checks: list[tuple[str, bool, str]] = []
    for metric, limit in rules.get("min", {}).items():
        value = summary[metric]["mean"]
        checks.append((f"{scenario}/{policy} {metric} mean", value >= limit, f"{value:.4f} >= {limit}"))
    for metric, limit in rules.get("max", {}).items():
        value = summary[metric]["mean"]
        checks.append((f"{scenario}/{policy} {metric} mean", value <= limit, f"{value:.4f} <= {limit}"))
    for key, limit in rules.get("paired_max", {}).items():
        metric, field = key.split(".", 1)
        value = _get(paired, policy, metric, field)
        checks.append((f"{scenario}/{policy} paired {metric} {field}", value <= limit, f"{value:.4f} <= {limit}"))
    for rule in rules:
        if rule not in {"min", "max", "paired_max"}:
            checks.append((f"{scenario}/{policy} {rule}", False, "unknown rule"))
    return checks


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Check benchmark results against thresholds.")
    parser.add_argument("--results", type=Path, default=Path("benchmarks/results.json"))
    parser.add_argument("--thresholds", type=Path, default=Path("benchmarks/thresholds.json"))
    parser.add_argument("--mode", default=None, help="threshold set to use; defaults to the results' mode")
    args = parser.parse_args(argv)
    results = json.loads(args.results.read_text())
    all_thresholds = json.loads(args.thresholds.read_text())
    mode = args.mode or results["meta"].get("mode", "full")
    checks = evaluate_gate(results, all_thresholds[mode])
    failed = 0
    for name, passed, detail in checks:
        print(f"{'PASS' if passed else 'FAIL'}  {name}: {detail}")
        failed += 0 if passed else 1
    print(f"{len(checks) - failed}/{len(checks)} checks passed (mode {mode})")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
