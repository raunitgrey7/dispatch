"""``python -m dispatch.bench``: run the benchmark and write ``benchmarks/results.json``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dispatch.bench import BenchConfig, run_benchmark
from dispatch.config import build_scenarios
from dispatch.policies import available_policies


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run, print the Markdown report path."""
    parser = argparse.ArgumentParser(description="Evaluate all policies on all scenarios.")
    parser.add_argument("--seeds", type=int, default=30, help="number of evaluation seeds")
    parser.add_argument("--first-seed", type=int, default=1000)
    parser.add_argument("--jobs", type=int, default=2, help="worker processes")
    parser.add_argument("--scenarios", nargs="*", default=None, help="subset of scenario names")
    parser.add_argument("--policies", nargs="*", default=None, help="subset of policy names")
    parser.add_argument("--out", type=Path, default=Path("benchmarks"))
    parser.add_argument("--quick", action="store_true", help="CI mode: 6 seeds, baseline and tight_windows only")
    args = parser.parse_args(argv)
    cfg = BenchConfig(
        scenarios=args.scenarios or list(build_scenarios()),
        policies=args.policies or available_policies(),
        n_seeds=args.seeds,
        first_seed=args.first_seed,
        jobs=args.jobs,
        out_dir=args.out,
        mode="full",
    )
    if args.quick:
        cfg.mode = "quick"
        cfg.n_seeds = 6
        cfg.scenarios = args.scenarios or ["baseline", "tight_windows"]
    payload = run_benchmark(cfg, command=" ".join(["python", "-m", "dispatch.bench", *(argv or sys.argv[1:])]))
    print((cfg.out_dir / "results.md").read_text())
    print(f"wrote {cfg.out_dir / 'results.json'} in {payload['meta']['wall_seconds']:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
