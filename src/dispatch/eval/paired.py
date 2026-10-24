"""Paired statistics for policies evaluated on the same seeds.

For two policies A and B run on the same n seeds, the quantity of interest is
the per-episode difference d_i = A_i - B_i. The functions here return its
mean, a percentile bootstrap confidence interval, a two-sided sign-flip
permutation p-value for the null of zero median difference, the fraction of
episodes where A was strictly better (lower), and the paired effect size
(mean difference over the standard deviation of the differences).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

DEFAULT_RESAMPLES = 10_000


@dataclass(frozen=True, slots=True)
class PairedResult:
    """Outcome of comparing metric values of A against B, episode by episode."""

    n: int
    mean_a: float
    mean_b: float
    mean_diff: float
    ci_low: float
    ci_high: float
    p_value: float
    win_rate: float
    effect_size: float
    level: float

    def as_dict(self) -> dict[str, Any]:
        """Plain dictionary for JSON output."""
        return asdict(self)

    @property
    def significant(self) -> bool:
        """True when the confidence interval excludes zero."""
        return self.ci_low > 0.0 or self.ci_high < 0.0


def bootstrap_mean_ci(
    values: list[float] | np.ndarray,
    seed: int = 0,
    n_resamples: int = DEFAULT_RESAMPLES,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of ``values``."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError("cannot bootstrap an empty sample")
    if arr.size == 1:
        return float(arr[0]), float(arr[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = arr[idx].mean(axis=1)
    alpha = (1.0 - level) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return float(low), float(high)


def sign_flip_p_value(diffs: np.ndarray, seed: int = 0, n_resamples: int = DEFAULT_RESAMPLES) -> float:
    """Two-sided Monte Carlo sign-flip permutation test of mean(diffs) == 0."""
    if diffs.size == 0:
        raise ValueError("cannot test an empty sample")
    observed = abs(float(diffs.mean()))
    if observed == 0.0:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_resamples, diffs.size))
    perm = np.abs((signs * diffs).mean(axis=1))
    return float((np.count_nonzero(perm >= observed - 1e-12) + 1) / (n_resamples + 1))


def paired_comparison(
    a: list[float] | np.ndarray,
    b: list[float] | np.ndarray,
    seed: int = 0,
    n_resamples: int = DEFAULT_RESAMPLES,
    level: float = 0.95,
) -> PairedResult:
    """Compare A against B on paired samples; negative ``mean_diff`` means A is lower."""
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    if a_arr.shape != b_arr.shape or a_arr.ndim != 1:
        raise ValueError("paired samples must be one-dimensional and of equal length")
    if a_arr.size == 0:
        raise ValueError("paired samples must not be empty")
    diffs = a_arr - b_arr
    low, high = bootstrap_mean_ci(diffs, seed=seed, n_resamples=n_resamples, level=level)
    std = float(diffs.std(ddof=1)) if diffs.size > 1 else 0.0
    return PairedResult(
        n=int(diffs.size),
        mean_a=float(a_arr.mean()),
        mean_b=float(b_arr.mean()),
        mean_diff=float(diffs.mean()),
        ci_low=low,
        ci_high=high,
        p_value=sign_flip_p_value(diffs, seed=seed, n_resamples=n_resamples),
        win_rate=float(np.mean(diffs < 0.0)),
        effect_size=float(diffs.mean() / std) if std > 0.0 else 0.0,
        level=level,
    )
