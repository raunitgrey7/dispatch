"""Render ``results.json`` as Markdown tables (the README copies these verbatim)."""

from __future__ import annotations

from typing import Any


def _pct(value: float) -> str:
    return f"{100.0 * value:.1f}"


def _delta_cell(paired: dict[str, Any] | None) -> str:
    if paired is None:
        return "baseline"
    pct = 100.0 * paired["mean_diff"] / paired["mean_b"] if paired["mean_b"] else 0.0
    return f"{pct:+.1f}% [{paired['ci_low']:+.1f}, {paired['ci_high']:+.1f}]"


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
            "| {p} | {ot} | {late:.1f} | {p95:.1f} | {dist:.1f} | {util} | {cost:.1f} | {delta} | {ms:.1f} |".format(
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
        "comparison column is the mean paired difference in cost against greedy with a 95% bootstrap "
        "interval (negative is better).",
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
