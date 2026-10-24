"""Command-line interface."""

from __future__ import annotations

import json

import pytest

from dispatch.cli import main


def test_list_prints_scenarios_and_policies(capsys) -> None:
    assert main(["list"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "baseline" in out["scenarios"] and "greedy" in out["policies"]


def test_run_prints_metrics(capsys) -> None:
    assert main(["run", "--scenario", "tiny", "--policy", "greedy", "--seed", "1000"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["metrics"]["n_orders"] > 0 and out["policy"] == "greedy"


def test_compare_prints_paired_result(capsys) -> None:
    assert (
        main(["compare", "--scenario", "tiny", "--policy-a", "local_search", "--policy-b", "greedy", "--seeds", "2"])
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert out["paired"]["cost"]["n"] == 2


def test_determinism_command_passes(capsys) -> None:
    assert main(["determinism", "--scenario", "tiny", "--policy", "greedy", "--seed", "1000"]) == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True


def test_missing_command_is_an_error() -> None:
    with pytest.raises(SystemExit):
        main([])
