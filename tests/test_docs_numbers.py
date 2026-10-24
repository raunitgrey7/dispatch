"""Every number in the README results table must come from benchmarks/results.json."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from dispatch.bench.report import scenario_table

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT / "benchmarks" / "results.json").exists(), reason="benchmark not run yet")
def test_readme_tables_match_results_json() -> None:
    results = json.loads((ROOT / "benchmarks" / "results.json").read_text())
    readme = (ROOT / "README.md").read_text()
    for scenario, summary in results["summary"].items():
        table = scenario_table(scenario, summary, results["paired"].get(scenario, {}), results["policies"])
        rows = [line for line in table.splitlines() if line.startswith("| ") and not line.startswith("| policy")]
        for row in rows:
            assert row in readme, f"README row out of date: {row}"


@pytest.mark.skipif(not (ROOT / "benchmarks" / "results.md").exists(), reason="benchmark not run yet")
def test_results_markdown_matches_results_json() -> None:
    results = json.loads((ROOT / "benchmarks" / "results.json").read_text())
    md = (ROOT / "benchmarks" / "results.md").read_text()
    assert results["meta"]["git_commit"] in md or results["meta"]["git_commit"] == "unknown"
    for scenario in results["summary"]:
        assert re.search(rf"^### {scenario}$", md, flags=re.M)
