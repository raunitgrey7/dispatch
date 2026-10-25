"""Render ``results.json`` as Markdown tables and refresh the README results section from them."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _pct(value: float) -> str:
    return f"{100.0 * value:.1f}"


def _delta_cell(paired: dict[str, Any] | None) -> str:
    """Mean paired cost difference with its interval (both in cost units), then the relative change."""
    if paired is None:
        return "baseline"
    pct = 100.0 * paired["mean_diff"] / paired["mean_b"] if paired["mean_b"] else 0.0
    return f"{paired['mean_diff']:+.1f} [{paired['ci_low']:+.1f}, {paired['ci_high']:+.1f}] ({pct:+.1f}%)"


def scenario_table(name: str, summary: dict[str, Any], paired: dict[str, Any], policies: list[str]) -> str:
    """One Markdown table for one scenario."""
    lines = [
        f"### {name}",
        "",
        "| policy | on-time % | late min | p95 late min | distance km | utilisation % | cost "
        "| cost vs greedy (95% CI) | ms/decision |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for policy in policies:
        row = summary.get(policy)
        if row is None:
            continue
        delta = paired.get(policy, {}).get("cost") if policy in paired else None
        lines.append(
            "| {p} | {ot} | {late:.1f} | {p95:.1f} | {dist:.1f} | {util} | {cost:.1f} | {delta} | {ms:.2f} |".format(
                p=policy,
                ot=_pct(row["on_time_rate"]["mean"]),
                late=row["late_minutes_total"]["mean"],
                p95=row["late_minutes_p95"]["mean"],
                dist=row["distance_km"]["mean"],
                util=_pct(row["vehicle_utilisation"]["mean"]),
                cost=row["cost"]["mean"],
                delta=_delta_cell(delta),
                ms=row["decision_ms_mean"],
            )
        )
    return "\n".join(lines) + "\n"


def render_markdown(payload: dict[str, Any]) -> str:
    """Full Markdown report: metadata, one table per scenario, determinism results."""
    meta = payload["meta"]
    policies = payload["policies"]
    parts = [
        "# Benchmark results",
        "",
        f"Generated {meta['timestamp']} at commit `{meta['git_commit']}` with `{meta['command']}`.",
        f"Seeds {meta['seeds'][0]} to {meta['seeds'][-1]} ({len(meta['seeds'])} episodes per cell), "
        f"mode `{meta['mode']}`, wall time {meta['wall_seconds']:.0f} s.",
        "",
        "Means over the evaluation seeds. The cost column is kilometres driven plus late minutes; the "
        "comparison column is the mean paired difference in cost against greedy with its 95% bootstrap "
        "interval, both in cost units, and the difference relative to greedy's mean (negative is better).",
        "",
    ]
    for scenario, summary in payload["summary"].items():
        parts.append(scenario_table(scenario, summary, payload["paired"].get(scenario, {}), policies))
    parts.append("### Determinism gate")
    parts.append("")
    parts.append("| policy | runs | identical | result |")
    parts.append("|---|---:|---|---|")
    for policy, report in payload["determinism"].items():
        parts.append(
            f"| {policy} | {len(report['digests'])} | {len(set(report['digests']))} distinct digest(s) | "
            f"{'PASS' if report['passed'] else 'FAIL'} |"
        )
    return "\n".join(parts) + "\n"


README_START = "<!-- results:start -->"
README_END = "<!-- results:end -->"


def readme_section(payload: dict[str, Any]) -> str:
    """The results section injected into the README: one table per scenario plus the determinism line."""
    meta = payload["meta"]
    parts = [
        README_START,
        f"Measured by `{meta['command']}` at commit `{meta['git_commit']}` on {meta['timestamp']} "
        f"({meta['versions']['platform']}, Python {meta['versions']['python']}, torch {meta['versions']['torch']}, "
        f"OR-Tools {meta['versions']['ortools']}); {len(meta['seeds'])} episodes per cell, seeds "
        f"{meta['seeds'][0]} to {meta['seeds'][-1]}. Cost is kilometres plus late minutes; the comparison "
        "column is the mean paired cost difference against greedy with its 95% bootstrap interval, both in cost "
        "units, followed by the difference relative to greedy's mean (negative is better).",
        "",
    ]
    for scenario, summary in payload["summary"].items():
        parts.append(scenario_table(scenario, summary, payload["paired"].get(scenario, {}), payload["policies"]))
    passed = [p for p, r in payload["determinism"].items() if r["passed"]]
    failed = [p for p, r in payload["determinism"].items() if not r["passed"]]
    line = f"Determinism gate (two in-process runs and one fresh interpreter, seed {meta['seeds'][0]}): "
    line += f"{len(passed)} of {len(payload['determinism'])} policies identical"
    line += f"; failed: {', '.join(failed)}." if failed else "."
    parts.extend([line, README_END])
    return "\n".join(parts)


def update_readme(readme_path: Path, payload: dict[str, Any]) -> None:
    """Replace the text between the README markers with the current results."""
    text = readme_path.read_text()
    start, end = text.find(README_START), text.find(README_END)
    if start < 0 or end < 0:
        raise ValueError("README is missing the results markers")
    new = text[:start] + readme_section(payload) + text[end + len(README_END) :]
    readme_path.write_text(new)


def main(argv: list[str] | None = None) -> int:
    """Re-render ``results.md`` and the README results section from ``results.json`` without re-running anything."""
    parser = argparse.ArgumentParser(description="Render benchmark results.")
    parser.add_argument("--results", type=Path, default=Path("benchmarks/results.json"))
    parser.add_argument("--markdown", type=Path, default=None, help="write the Markdown report to this file")
    parser.add_argument("--readme", type=Path, default=None, help="README file whose results section to update")
    args = parser.parse_args(argv)
    payload = json.loads(args.results.read_text())
    if args.markdown is not None:
        args.markdown.write_text(render_markdown(payload))
        print(f"wrote {args.markdown}")
    if args.readme is not None:
        update_readme(args.readme, payload)
        print(f"updated {args.readme}")
    if args.markdown is None and args.readme is None:
        print(render_markdown(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
