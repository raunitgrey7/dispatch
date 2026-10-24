"""Determinism gate: the same seed must give the same trajectory, byte for byte.

The gate runs an episode twice in the current process and once more in a
fresh interpreter (a subprocess), and compares the trajectory digests. The
subprocess run catches state that leaks between runs inside one process, such
as module-level caches or solver state, which an in-process repeat would miss.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import asdict, dataclass
from typing import Any

from dispatch.config import get_scenario
from dispatch.eval.runner import run_episode
from dispatch.policies import make_policy


@dataclass(frozen=True, slots=True)
class DeterminismReport:
    """Digests of repeated runs and whether they all agree."""

    scenario: str
    policy: str
    seed: int
    digests: tuple[str, ...]
    passed: bool

    def as_dict(self) -> dict[str, Any]:
        """Plain dictionary for JSON output."""
        return asdict(self)


def episode_digest(scenario: str, policy: str, seed: int) -> str:
    """Digest of one episode run in this process."""
    result, _ = run_episode(get_scenario(scenario), make_policy(policy), seed)
    return result.digest


def subprocess_digest(scenario: str, policy: str, seed: int) -> str:
    """Digest of one episode run in a fresh interpreter."""
    cmd = [sys.executable, "-m", "dispatch.eval.determinism", scenario, policy, str(seed), "--digest-only"]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=1800)
    return out.stdout.strip().splitlines()[-1]


def determinism_gate(scenario: str, policy: str, seed: int, *, use_subprocess: bool = True) -> DeterminismReport:
    """Run the episode repeatedly and report whether every digest matches."""
    digests = [episode_digest(scenario, policy, seed), episode_digest(scenario, policy, seed)]
    if use_subprocess:
        digests.append(subprocess_digest(scenario, policy, seed))
    return DeterminismReport(
        scenario=scenario,
        policy=policy,
        seed=seed,
        digests=tuple(digests),
        passed=len(set(digests)) == 1,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI: print the digest, or run the full gate and exit non-zero on failure."""
    parser = argparse.ArgumentParser(description="Determinism gate for a policy on one seed.")
    parser.add_argument("scenario")
    parser.add_argument("policy")
    parser.add_argument("seed", type=int)
    parser.add_argument("--digest-only", action="store_true", help="print one digest and exit")
    args = parser.parse_args(argv)
    if args.digest_only:
        print(episode_digest(args.scenario, args.policy, args.seed))
        return 0
    report = determinism_gate(args.scenario, args.policy, args.seed)
    for digest in report.digests:
        print(digest)
    print("PASS" if report.passed else "FAIL")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
