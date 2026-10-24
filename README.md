# dispatch

Reinforcement learning against optimisation for last-mile fleet dispatch: a
seeded discrete-event simulator of same-day delivery, five dispatch policies
(two baselines, two operations-research re-optimisers, one PPO agent), a
paired evaluation harness with confidence intervals and a determinism gate,
what-if scenarios, a FastAPI service and a dashboard that replays episodes.

Everything runs on a laptop CPU with no network at runtime. Every number in
this file was produced by `make bench` and is checked against
`benchmarks/results.json` by the test suite.

## What it does

A city of 10 by 10 km has two stores and six vans. Orders arrive through the
day (about 200, with a midday and an evening peak), each from a customer in
one of four neighbourhoods, promised within 60 to 120 minutes. A van must
pick the parcel up at the store and deliver it before the promise; travel is
slower at commuting peaks and noisy. At every order arrival a dispatch policy
decides which van takes it, and may rewrite the fleet's routes.

Policies:

| policy | kind | what it does |
|---|---|---|
| `nearest` | naive baseline | closest van takes the order and appends it to its route |
| `greedy` | industry baseline | cheapest insertion (distance plus planned lateness) over all vans |
| `local_search` | OR heuristic | greedy insertion, then relocate and 2-opt over the whole fleet plan; bounded by evaluations, so deterministic |
| `ortools` | OR solver | greedy warm start, then OR-Tools guided local search on a pickup-and-delivery model with soft deadlines; stops after a fixed number of solutions |
| `ppo` | reinforcement learning | PyTorch actor-critic over per-vehicle insertion features, warm-started from the greedy rule and trained with PPO for a few CPU minutes |

All policies optimise the same cost, kilometres driven plus late minutes, and
are scored on the same seeded days.

## Why

Dispatching is where learning and optimisation meet in practice. Operations
research gives strong, explainable route optimisers; reinforcement learning
promises to anticipate demand that a myopic optimiser cannot see. The claim is
easy to make and hard to measure: day-to-day demand variance dwarfs the
difference between good policies, so unpaired comparisons prove nothing. This
project builds the measurement first (common random numbers, paired bootstrap
intervals, a determinism gate) and then lets the policies compete.

## Architecture

```mermaid
flowchart LR
    subgraph sim[dispatch.sim]
        demand[demand: NHPP orders] --> world[world: event loop, vehicles, validation]
        travel[travel: circuity, peaks, noise] --> world
        plan[plan: schedule, cheapest insertion] --> world
        world --> features[features] --> env[DispatchEnv, Gymnasium]
    end
    subgraph policies[dispatch.policies]
        greedy[nearest / greedy] 
        ls[local_search]
        ort[ortools]
        ppo[ppo: DispatchNet]
    end
    world -- order arrival --> policies
    policies -- Assign / Replan --> world
    subgraph eval[dispatch.eval and dispatch.bench]
        runner[runner: seeded episodes] --> paired[paired bootstrap CIs]
        runner --> det[determinism gate]
        paired --> results[results.json, results.md, gate]
    end
    env --> train[dispatch.train: PPO] --> ppo
    world --> runner
    subgraph api[dispatch.api]
        fastapi[FastAPI: episodes, compare, whatif, health, metrics] --> dash[dashboard: replay, intervals]
    end
    runner --> fastapi
```

`docs/ARCHITECTURE.md` describes every module and the data flow;
`docs/EVALUATION.md` describes the synthetic world, the metrics and the
statistics.

## Quickstart

```
cd ~/forge/dispatch
make setup        # uv sync, Python 3.13, CPU torch, OR-Tools
make test         # 150+ tests
make bench        # all policies on all scenarios, 30 seeds; writes benchmarks/results.json
make serve        # API and dashboard at http://127.0.0.1:8000
```

Other targets: `make lint`, `make train` (retrain the committed PPO
checkpoint, about four minutes), `make bench-quick` (the CI variant),
`make determinism`, `make docker-build`. The CLI mirrors the library:
`uv run dispatch run --scenario surge --policy ortools --seed 1003`,
`uv run dispatch compare --policy-a ppo --policy-b greedy --seeds 30`.

Set `APP_API_KEY` to require an `X-API-Key` header on `/api/*`; `/health` and
`/metrics` stay open.

## Measured results

<!-- results:start -->
<!-- results:end -->

### Reading the tables

* `cost` is the quantity every policy optimises: kilometres plus late
  minutes, equal weights. The paired column compares each policy against
  greedy on the same 30 days; an interval that excludes zero is a real
  difference at the 95 percent level, anything else is not resolved by 30
  seeds.
* `ms/decision` is the mean wall time per dispatch decision on the benchmark
  machine, including route re-optimisation for the OR policies.
* The `nearest` row is the floor: it shows what the planning in the other
  policies is worth.

## Limitations

* The world is synthetic. Its generators are motivated and documented in
  `docs/EVALUATION.md`, but no operator data was used; absolute numbers
  describe this world.
* The PPO agent only chooses the vehicle; routing is always cheapest
  insertion. The OR policies also re-sequence routes, so the comparison
  "learning versus optimisation" is really "learned assignment versus
  re-optimised routing". A hybrid (learned assignment plus local search) is
  the obvious next experiment.
* PPO training is capped at a few CPU minutes by design. The agent starts
  exactly at the greedy rule and can only improve where the data says so;
  with this budget the improvement is small (see the tables and REPORT.md).
* OR-Tools works in integer metres and tenths of a minute with the speed
  factor frozen at decision time; the simulator uses time-dependent speeds.
* No vehicle diversion: a van finishes the leg it is on before a new plan
  takes effect. No order rejection: every order must be served.
* The API runs simulations synchronously and bounds request sizes (at most
  20 seeds per comparison); the benchmark harness, not the API, is for large
  runs.

## Roadmap

* Hybrid `ppo_ls` policy: learned assignment followed by local search.
* A deferral action (hold an order for the next decision) to let the agent
  batch deliveries.
* Longer training with the same seeded, worker-count-independent trainer, and
  a learning-curve benchmark.
* An optional LLM explanation of a comparison (Anthropic SDK behind a flag),
  never on the evaluation path.
* Real road networks via OSM distance matrices as a drop-in `TravelModel`.
