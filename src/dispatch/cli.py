"""Command-line entry point: ``dispatch <command>``.

Thin wrappers over the library so that every number in the docs has a one-line
command behind it. ``run`` simulates one episode and prints its metrics,
``compare`` runs a paired comparison, ``determinism`` runs the gate, ``bench``
and ``train`` forward to their modules, ``serve`` starts the API.
"""

from __future__ import annotations

import argparse
import json
import sys

from dispatch.config import build_scenarios, get_scenario
from dispatch.eval.determinism import determinism_gate
from dispatch.eval.paired import paired_comparison
from dispatch.eval.runner import run_episode
from dispatch.policies import available_policies, make_policy


def cmd_run(args: argparse.Namespace) -> int:
    result, _ = run_episode(get_scenario(args.scenario), make_policy(args.policy), args.seed)
    print(json.dumps(result.as_dict(), indent=2))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    cfg = get_scenario(args.scenario)
    seeds = list(range(args.first_seed, args.first_seed + args.seeds))
    policies = {name: make_policy(name) for name in (args.policy_a, args.policy_b)}
    costs = {name: [run_episode(cfg, pol, s)[0].metrics for s in seeds] for name, pol in policies.items()}
    out = {}
    for metric in ("cost", "on_time_rate", "late_minutes_total", "distance_km"):
        a = [getattr(m, metric) for m in costs[args.policy_a]]
        b = [getattr(m, metric) for m in costs[args.policy_b]]
        out[metric] = paired_comparison(a, b, seed=0).as_dict()
    print(
        json.dumps(
            {"scenario": args.scenario, "a": args.policy_a, "b": args.policy_b, "seeds": seeds, "paired": out}, indent=2
        )
    )
    return 0


def cmd_determinism(args: argparse.Namespace) -> int:
    report = determinism_gate(args.scenario, args.policy, args.seed)
    print(json.dumps(report.as_dict(), indent=2))
    return 0 if report.passed else 1


def cmd_list(_: argparse.Namespace) -> int:
    print(json.dumps({"scenarios": list(build_scenarios()), "policies": available_policies()}, indent=2))
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    from dispatch.bench.__main__ import main as bench_main

    return bench_main(args.rest)


def cmd_train(args: argparse.Namespace) -> int:
    from dispatch.train.ppo_train import main as train_main

    return train_main(args.rest)


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("dispatch.api.app:app", host=args.host, port=args.port, log_level="info")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """All sub-commands and their arguments."""
    parser = argparse.ArgumentParser(prog="dispatch", description="Fleet dispatch simulator, policies and evaluation.")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="simulate one episode and print its metrics")
    run.add_argument("--scenario", default="baseline")
    run.add_argument("--policy", default="greedy")
    run.add_argument("--seed", type=int, default=1000)
    run.set_defaults(func=cmd_run)

    compare = sub.add_parser("compare", help="paired comparison of two policies on the same seeds")
    compare.add_argument("--scenario", default="baseline")
    compare.add_argument("--policy-a", default="local_search")
    compare.add_argument("--policy-b", default="greedy")
    compare.add_argument("--seeds", type=int, default=10)
    compare.add_argument("--first-seed", type=int, default=1000)
    compare.set_defaults(func=cmd_compare)

    det = sub.add_parser("determinism", help="run the determinism gate for one policy")
    det.add_argument("--scenario", default="baseline")
    det.add_argument("--policy", default="greedy")
    det.add_argument("--seed", type=int, default=1000)
    det.set_defaults(func=cmd_determinism)

    sub.add_parser("list", help="list scenarios and available policies").set_defaults(func=cmd_list)

    bench = sub.add_parser("bench", help="run the benchmark (arguments are passed through)")
    bench.add_argument("rest", nargs=argparse.REMAINDER)
    bench.set_defaults(func=cmd_bench)

    train = sub.add_parser("train", help="train the PPO dispatcher (arguments are passed through)")
    train.add_argument("rest", nargs=argparse.REMAINDER)
    train.set_defaults(func=cmd_train)

    serve = sub.add_parser("serve", help="start the API and dashboard")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse and dispatch to the sub-command."""
    args = build_parser().parse_args(argv if argv is not None else sys.argv[1:])
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
