"""Evaluation: fixed-seed runs, paired statistics, determinism gate and scenario sweeps.

The central idea is common random numbers: every policy is run on the same
episode seeds, so differences between policies are measured within an episode
and the between-episode variance (which is large: demand varies a lot from day
to day) cancels out. All confidence intervals are bootstrap intervals of the
paired difference, and all p-values come from a sign-flip permutation test, so
no distributional assumption is needed and no statistics dependency either.
"""

from dispatch.eval.paired import PairedResult, bootstrap_mean_ci, paired_comparison
from dispatch.eval.runner import EpisodeResult, run_episode

__all__ = ["EpisodeResult", "PairedResult", "bootstrap_mean_ci", "paired_comparison", "run_episode"]
