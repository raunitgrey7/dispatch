"""Paired statistics, episode runner, determinism gate and sweeps."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from dispatch.eval.determinism import determinism_gate, episode_digest
from dispatch.eval.paired import bootstrap_mean_ci, paired_comparison, sign_flip_p_value
from dispatch.eval.runner import run_episode
from dispatch.eval.sweep import evaluation_seeds, sweep
from dispatch.policies.greedy import GreedyPolicy
from tests.conftest import TEST_SEED


def test_bootstrap_interval_covers_the_true_mean_most_of_the_time() -> None:
    rng = np.random.default_rng(0)
    covered = 0
    for i in range(60):
        sample = rng.normal(loc=5.0, scale=2.0, size=25)
        low, high = bootstrap_mean_ci(sample, seed=i, n_resamples=2000)
        covered += low <= 5.0 <= high
    assert covered >= 50


def test_bootstrap_interval_shrinks_with_more_data() -> None:
    rng = np.random.default_rng(1)
    small = bootstrap_mean_ci(rng.normal(size=10), seed=0, n_resamples=2000)
    large = bootstrap_mean_ci(rng.normal(size=400), seed=0, n_resamples=2000)
    assert (large[1] - large[0]) < (small[1] - small[0])


def test_bootstrap_edge_cases() -> None:
    assert bootstrap_mean_ci([4.0]) == (4.0, 4.0)
    with pytest.raises(ValueError):
        bootstrap_mean_ci([])


def test_identical_samples_give_zero_difference_and_p_one() -> None:
    a = [1.0, 2.0, 3.0, 4.0]
    result = paired_comparison(a, a)
    assert result.mean_diff == 0.0 and result.p_value == 1.0 and not result.significant
    assert result.win_rate == 0.0 and result.effect_size == 0.0


def test_clear_shift_is_detected() -> None:
    rng = np.random.default_rng(2)
    b = rng.normal(size=30)
    a = b - 1.0 + rng.normal(scale=0.1, size=30)
    result = paired_comparison(a, b, seed=0)
    assert result.ci_high < 0.0 and result.significant
    assert result.p_value < 0.01 and result.win_rate == 1.0 and result.effect_size < -3.0


@given(st.lists(st.floats(min_value=-100, max_value=100, allow_nan=False), min_size=2, max_size=30))
def test_paired_result_is_internally_consistent(values: list[float]) -> None:
    b = [0.0] * len(values)
    result = paired_comparison(values, b, seed=0, n_resamples=500)
    assert result.ci_low <= result.mean_diff + 1e-9 and result.mean_diff - 1e-9 <= result.ci_high
    assert 0.0 <= result.win_rate <= 1.0 and 0.0 < result.p_value <= 1.0
    assert result.n == len(values)


def test_paired_comparison_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        paired_comparison([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        paired_comparison([], [])
    with pytest.raises(ValueError):
        sign_flip_p_value(np.array([]))


def test_sign_flip_is_two_sided() -> None:
    diffs = np.array([1.0, 1.2, 0.9, 1.1, 1.0, 0.8, 1.3, 1.0])
    assert sign_flip_p_value(diffs, seed=0) == pytest.approx(sign_flip_p_value(-diffs, seed=0))


def test_run_episode_reports_timing_and_digest(tiny_cfg) -> None:
    result, world = run_episode(tiny_cfg, GreedyPolicy(), TEST_SEED)
    assert result.n_decisions == len(world.orders) and result.policy == "greedy"
    assert result.decision_ms_mean > 0.0 and result.decision_ms_max >= result.decision_ms_mean
    assert len(result.digest) == 64 and result.as_dict()["metrics"]["n_orders"] == len(world.orders)


def test_determinism_gate_in_process() -> None:
    report = determinism_gate("tiny", "greedy", TEST_SEED, use_subprocess=False)
    assert report.passed and len(report.digests) == 2
    assert report.digests[0] == episode_digest("tiny", "greedy", TEST_SEED)


def test_determinism_gate_across_processes() -> None:
    report = determinism_gate("tiny", "local_search", TEST_SEED, use_subprocess=True)
    assert report.passed and len(report.digests) == 3


def test_evaluation_seeds_are_consecutive() -> None:
    assert evaluation_seeds(3) == [1000, 1001, 1002]
    assert evaluation_seeds(2, first=5) == [5, 6]


def test_sweep_order_is_canonical_and_parallel_safe() -> None:
    seeds = [TEST_SEED, TEST_SEED + 1]
    serial = sweep(["tiny"], ["greedy", "nearest"], seeds, jobs=1)
    parallel = sweep(["tiny"], ["greedy", "nearest"], seeds, jobs=2)
    assert [(r.policy, r.seed) for r in serial] == [
        ("greedy", 1000),
        ("greedy", 1001),
        ("nearest", 1000),
        ("nearest", 1001),
    ]
    assert [r.digest for r in serial] == [r.digest for r in parallel]
