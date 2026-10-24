"""Metric helpers."""

from __future__ import annotations

from dispatch.sim.metrics import percentile


def test_percentile_nearest_rank() -> None:
    values = [float(v) for v in range(1, 11)]
    assert percentile(values, 0.0) == 1.0
    assert percentile(values, 100.0) == 10.0
    assert percentile(values, 50.0) in (5.0, 6.0)
    assert percentile([], 95.0) == 0.0


def test_percentile_is_order_independent() -> None:
    assert percentile([3.0, 1.0, 2.0], 95.0) == percentile([1.0, 2.0, 3.0], 95.0)
