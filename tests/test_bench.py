"""Benchmark harness, report and gate."""

from __future__ import annotations

import json
from pathlib import Path

from dispatch.bench import BenchConfig, paired_against_baseline, run_benchmark, summarise
from dispatch.bench.gate import evaluate_gate
from dispatch.bench.report import render_markdown
from dispatch.eval.sweep import sweep
from tests.conftest import TEST_SEED


def _results():
    return sweep(["tiny"], ["greedy", "nearest"], [TEST_SEED, TEST_SEED + 1], jobs=1)


def test_summarise_has_means_and_intervals() -> None:
    summary = summarise(_results())
    cell = summary["tiny"]["greedy"]
    assert cell["n_episodes"] == 2
    assert cell["cost"]["ci_low"] <= cell["cost"]["mean"] <= cell["cost"]["ci_high"]
    assert cell["decision_ms_mean"] > 0.0


def test_paired_against_baseline_excludes_the_baseline_itself() -> None:
    paired = paired_against_baseline(_results())
    assert set(paired["tiny"]) == {"nearest"}
    assert paired["tiny"]["nearest"]["cost"]["n"] == 2


def test_render_markdown_lists_policies_and_determinism() -> None:
    results = _results()
    payload = {
        "meta": {
            "timestamp": "now",
            "git_commit": "abc",
            "command": "cmd",
            "seeds": [1000, 1001],
            "mode": "full",
            "wall_seconds": 1.0,
        },
        "policies": ["greedy", "nearest"],
        "summary": summarise(results),
        "paired": paired_against_baseline(results),
        "determinism": {"greedy": {"digests": ["a", "a"], "passed": True}},
    }
    md = render_markdown(payload)
    assert "| greedy |" in md and "| nearest |" in md and "PASS" in md and "### tiny" in md


def test_gate_checks_pass_and_fail_as_configured() -> None:
    results = {
        "summary": {
            "tiny": {"greedy": {"on_time_rate": {"mean": 0.9}, "cost": {"mean": 100.0}, "decision_ms_mean": 2.0}}
        },
        "paired": {"tiny": {"greedy": {}}},
        "determinism": {
            "greedy": {"digests": ["x", "x"], "passed": True},
            "ppo": {"digests": ["x", "y"], "passed": False},
        },
    }
    thresholds = {
        "determinism_all_pass": True,
        "scenarios": {"tiny": {"greedy": {"min": {"on_time_rate": 0.8}, "max": {"cost": 50.0}}}},
        "decision_ms_mean_max": {"greedy": 5.0},
    }
    checks = {name: passed for name, passed, _ in evaluate_gate(results, thresholds)}
    assert checks["determinism[greedy]"] and not checks["determinism[ppo]"]
    assert checks["tiny/greedy on_time_rate mean"] and not checks["tiny/greedy cost mean"]
    assert checks["tiny/greedy ms/decision"]


def test_gate_paired_rule_and_missing_policy() -> None:
    results = {
        "summary": {"tiny": {"greedy": {"decision_ms_mean": 1.0}, "nearest": {"decision_ms_mean": 1.0}}},
        "paired": {"tiny": {"nearest": {"cost": {"ci_high": -3.0, "mean_diff": -5.0}}}},
        "determinism": {},
    }
    thresholds = {
        "scenarios": {
            "tiny": {"nearest": {"paired_max": {"cost.ci_high": 0.0}, "bogus": 1}, "ppo": {"max": {"cost": 1.0}}}
        }
    }
    checks = {name: passed for name, passed, _ in evaluate_gate(results, thresholds)}
    assert checks["tiny/nearest paired cost ci_high"]
    assert checks["tiny/nearest bogus"] is False
    assert checks["tiny/ppo"] is False


def test_run_benchmark_writes_json_and_markdown(tmp_path: Path) -> None:
    cfg = BenchConfig(
        scenarios=["tiny"], policies=["greedy", "nearest"], n_seeds=2, jobs=1, out_dir=tmp_path, mode="quick"
    )
    payload = run_benchmark(cfg, command="test")
    data = json.loads((tmp_path / "results.json").read_text())
    assert data["meta"]["command"] == "test" and data["meta"]["seeds"] == [1000, 1001]
    assert set(data["summary"]["tiny"]) == {"greedy", "nearest"}
    assert all(report["passed"] for report in data["determinism"].values())
    assert (tmp_path / "results.md").read_text().startswith("# Benchmark results")
    assert payload["meta"]["wall_seconds"] > 0.0


def test_thresholds_file_has_both_modes() -> None:
    thresholds = json.loads(Path("benchmarks/thresholds.json").read_text())
    assert {"full", "quick"} <= set(thresholds)
    assert thresholds["full"]["determinism_all_pass"] is True
