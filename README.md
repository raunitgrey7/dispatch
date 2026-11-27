# dispatch

[![ci](https://github.com/raunitgrey7/dispatch/actions/workflows/ci.yml/badge.svg)](https://github.com/raunitgrey7/dispatch/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Reinforcement learning against optimisation for last-mile fleet dispatch: a
seeded discrete-event simulator of same-day delivery, five dispatch policies
(two baselines, two operations-research re-optimisers, one PPO agent), a
paired evaluation harness with confidence intervals and a determinism gate,
what-if scenarios, a FastAPI service and a dashboard that replays episodes.

Everything runs on a laptop CPU with no network at runtime. The result tables
below are generated from `benchmarks/results.json`, which `make bench` writes,
and a test fails if they drift from it. Numbers quoted in the prose are copied
from the same file; `REPORT.md` lists the command behind each one.

## What it does

A city of 10 by 10 km has two stores and six vans. Orders arrive through the
day with a midday and an evening peak (200 expected per day; the 30 evaluation
days have between 160 and 227, mean 198.4), each from a customer in one of
four neighbourhoods, promised within 60 to 120 minutes. A van must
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
git clone https://github.com/raunitgrey7/dispatch.git && cd dispatch
make setup        # uv sync: Python 3.13, CPU torch, OR-Tools
make test         # 155 tests
make bench        # 900 episodes plus the gates; writes benchmarks/results.json (5378.5 s on the reference laptop)
make serve        # API and dashboard at http://127.0.0.1:8000
```

`make bench` is slow because OR-Tools re-optimises the whole fleet plan at
every decision, one per order (198.4 orders per baseline episode on average,
259.1 in `surge`). `make bench-quick` runs
the CI subset (two scenarios, six seeds, all five policies, the determinism
gate) and took 127.1 s on the same machine. Other targets: `make lint`,
`make train` (reproduces the committed PPO checkpoint bit for bit; 177.3 s in
the last run), `make gate`, `make determinism`, `make docker-build`. The CLI mirrors the library:
`uv run dispatch run --scenario surge --policy ortools --seed 1003`,
`uv run dispatch compare --policy-a ppo --policy-b greedy --seeds 30`.

Set `APP_API_KEY` to require an `X-API-Key` header on `/api/*`; `/health` and
`/metrics` stay open.

## Headline results

From `benchmarks/results.json` (30 evaluation days per scenario and policy,
paired against greedy on the same days):

* **Re-optimising routes pays, everywhere.** On the baseline, local search
  lowers cost against greedy by 101.1 (95% interval -124.1 to -80.2) and
  OR-Tools by 97.6 (-123.6 to -74.3); on-time delivery rises from 91.4% to
  96.8% and 97.1%. Both are significantly cheaper than greedy in all six
  scenarios.
* **The gap grows with stress.** With four vans instead of six, OR-Tools cuts
  mean cost from 5736.1 to 2991.0 and lifts on-time delivery from 41.0% to
  57.3%. Under a 30 percent demand surge it cuts cost from 2437.2 to 1211.5
  (on-time 66.6% to 85.2%).
* **The PPO agent did not beat greedy.** Its cost interval against greedy
  contains zero in all six scenarios (baseline +10.4, -18.4 to +42.0), and its
  on-time rate is significantly lower on the baseline (-2.94 points, -4.17 to
  -1.77) and with a third depot (-1.96 points, -3.05 to -0.91). It drives less
  (767.9 km against 794.9 km on the baseline) and delivers later: within its
  215.5 s training budget it learned to trade lateness for distance, with no
  significant net change in cost.
* **Decision latency.** On the baseline, greedy decides in 0.32 ms, PPO in
  0.61 ms, local search in 4.68 ms and OR-Tools in 60.10 ms. With four vans,
  OR-Tools averages 1120.49 ms per decision.
* **Determinism.** All five policies produce the same trajectory digest in two
  in-process runs and in a fresh interpreter (baseline, seed 1000). Caveat: in
  `fewer_vehicles` (22 of 30 episodes), `surge` (14) and `traffic` (7),
  OR-Tools had at least one decision that took 5 s or more, so its 5 s
  wall-clock safety limit probably cut those searches. Those cells depend on
  machine speed and load and are not guaranteed to reproduce bit for bit. The
  other three scenarios never reached the limit (worst OR-Tools decisions:
  986.1 ms, 572.0 ms and 3858.9 ms).

## Measured results

<!-- results:start -->
Measured by `python -m dispatch.bench --seeds 30 --jobs 3` at commit `6626ab4` on 2026-10-25T01:18:28+00:00 (macOS-26.5.1-arm64-arm-64bit-Mach-O, Python 3.13.17, torch 2.14.1, OR-Tools 9.15.6755); 30 episodes per cell, seeds 1000 to 1029. Cost is kilometres plus late minutes; the comparison column is the mean paired cost difference against greedy with its 95% bootstrap interval, both in cost units, followed by the difference relative to greedy's mean (negative is better).

### baseline

| policy | on-time % | late min | p95 late min | distance km | utilisation % | cost | cost vs greedy (95% CI) | ms/decision |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| nearest | 34.2 | 30926.4 | 541.9 | 1449.3 | 61.5 | 32375.7 | +31485.9 [+28403.6, +34465.0] (+3538.3%) | 0.01 |
| greedy | 91.4 | 94.9 | 3.0 | 794.9 | 80.8 | 889.8 | baseline | 0.32 |
| local_search | 96.8 | 19.5 | 0.1 | 769.2 | 79.8 | 788.7 | -101.1 [-124.1, -80.2] (-11.4%) | 4.68 |
| ortools | 97.1 | 19.1 | 0.2 | 773.1 | 80.1 | 792.3 | -97.6 [-123.6, -74.3] (-11.0%) | 60.10 |
| ppo | 88.4 | 132.3 | 4.6 | 767.9 | 78.9 | 900.2 | +10.4 [-18.4, +42.0] (+1.2%) | 0.61 |

### fewer_vehicles

| policy | on-time % | late min | p95 late min | distance km | utilisation % | cost | cost vs greedy (95% CI) | ms/decision |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| nearest | 15.6 | 58879.1 | 766.3 | 1457.3 | 77.3 | 60336.4 | +54600.3 [+50905.2, +58262.1] (+951.9%) | 0.01 |
| greedy | 41.0 | 5084.3 | 96.0 | 651.8 | 92.7 | 5736.1 | baseline | 2.24 |
| local_search | 55.8 | 2812.9 | 63.3 | 611.5 | 92.5 | 3424.4 | -2311.7 [-2608.2, -2025.1] (-40.3%) | 98.68 |
| ortools | 57.3 | 2392.1 | 56.6 | 598.8 | 92.6 | 2991.0 | -2745.1 [-3110.9, -2394.5] (-47.9%) | 1120.49 |
| ppo | 42.1 | 5118.6 | 95.1 | 650.7 | 92.2 | 5769.3 | +33.2 [-165.1, +255.9] (+0.6%) | 2.45 |

### surge

| policy | on-time % | late min | p95 late min | distance km | utilisation % | cost | cost vs greedy (95% CI) | ms/decision |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| nearest | 20.9 | 69567.0 | 818.7 | 1906.0 | 63.5 | 71473.1 | +69035.9 [+63823.9, +74357.7] (+2832.6%) | 0.02 |
| greedy | 66.6 | 1552.0 | 28.7 | 885.2 | 89.0 | 2437.2 | baseline | 1.51 |
| local_search | 82.3 | 520.1 | 10.9 | 845.8 | 88.2 | 1365.9 | -1071.3 [-1320.8, -820.6] (-44.0%) | 40.96 |
| ortools | 85.2 | 377.2 | 7.7 | 834.3 | 88.3 | 1211.5 | -1225.7 [-1526.1, -942.7] (-50.3%) | 614.01 |
| ppo | 65.0 | 1692.3 | 31.3 | 877.4 | 87.6 | 2569.7 | +132.5 [-65.0, +344.9] (+5.4%) | 1.21 |

### third_depot

| policy | on-time % | late min | p95 late min | distance km | utilisation % | cost | cost vs greedy (95% CI) | ms/decision |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| nearest | 43.4 | 20361.1 | 427.1 | 1251.7 | 61.4 | 21612.8 | +20816.1 [+18783.3, +22923.6] (+2613.0%) | 0.01 |
| greedy | 92.2 | 74.4 | 2.2 | 722.2 | 76.2 | 796.6 | baseline | 0.31 |
| local_search | 97.7 | 10.8 | 0.0 | 709.2 | 75.3 | 719.9 | -76.7 [-98.9, -56.9] (-9.6%) | 3.85 |
| ortools | 98.4 | 8.2 | 0.0 | 700.6 | 75.3 | 708.8 | -87.9 [-109.6, -68.5] (-11.0%) | 40.15 |
| ppo | 90.2 | 92.7 | 3.0 | 707.6 | 74.6 | 800.3 | +3.7 [-12.1, +21.1] (+0.5%) | 0.44 |

### tight_windows

| policy | on-time % | late min | p95 late min | distance km | utilisation % | cost | cost vs greedy (95% CI) | ms/decision |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| nearest | 25.4 | 34400.9 | 567.7 | 1449.3 | 61.5 | 35850.2 | +34583.7 [+31396.2, +37646.6] (+2730.6%) | 0.01 |
| greedy | 76.4 | 439.7 | 13.6 | 826.9 | 83.8 | 1266.5 | baseline | 0.25 |
| local_search | 83.8 | 233.6 | 7.2 | 809.3 | 83.0 | 1042.9 | -223.6 [-299.3, -159.5] (-17.7%) | 4.00 |
| ortools | 84.8 | 188.1 | 5.8 | 803.5 | 83.1 | 991.5 | -275.0 [-346.1, -211.7] (-21.7%) | 97.85 |
| ppo | 74.8 | 469.5 | 13.9 | 807.8 | 82.4 | 1277.3 | +10.8 [-68.1, +93.5] (+0.8%) | 0.36 |

### traffic

| policy | on-time % | late min | p95 late min | distance km | utilisation % | cost | cost vs greedy (95% CI) | ms/decision |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| nearest | 21.2 | 56331.1 | 856.0 | 1448.8 | 61.4 | 57779.8 | +55691.6 [+51476.3, +60124.6] (+2666.9%) | 0.01 |
| greedy | 65.7 | 1368.2 | 34.2 | 720.1 | 88.9 | 2088.2 | baseline | 0.61 |
| local_search | 78.4 | 591.9 | 17.3 | 696.5 | 88.4 | 1288.4 | -799.8 [-1000.7, -613.4] (-38.3%) | 13.78 |
| ortools | 80.1 | 498.3 | 15.5 | 694.0 | 88.1 | 1192.3 | -895.9 [-1116.9, -684.1] (-42.9%) | 304.02 |
| ppo | 66.3 | 1399.7 | 35.3 | 708.3 | 87.2 | 2108.0 | +19.8 [-118.7, +163.5] (+0.9%) | 0.73 |

Determinism gate (two in-process runs and one fresh interpreter, seed 1000): 5 of 5 policies identical.
<!-- results:end -->

### Reading the tables

* `cost` is the quantity every policy optimises: kilometres plus late
  minutes, equal weights. The paired column compares each policy against
  greedy on the same 30 days; an interval that excludes zero is a real
  difference at the 95 percent level, anything else is not resolved by 30
  seeds.
* `ms/decision` is the mean wall time per dispatch decision on the benchmark
  machine, including route re-optimisation for the OR policies. Other builds
  shared the machine during the run, so latencies are an upper bound for an
  idle machine, not a controlled measurement.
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
  exactly at the greedy rule; with this budget it did not beat greedy on the
  evaluation days (see the headline results and REPORT.md).
* The OR-Tools policy stops after 50 solutions, with a 5 s wall-clock limit as
  a safety net. In the three stressed scenarios that limit was probably
  reached in some decisions (see the determinism caveat above), so those
  OR-Tools numbers depend on the machine.
* OR-Tools works in integer metres and tenths of a minute with the speed
  factor frozen at decision time; the simulator uses time-dependent speeds.
* No vehicle diversion: a van finishes the leg it is on before a new plan
  takes effect. No order rejection: every order must be served.
* The API runs simulations synchronously and bounds request sizes (at most
  20 seeds per comparison); the benchmark harness, not the API, is for large
  runs.

## Roadmap

* Make the OR-Tools budget purely count-based (or raise the safety limit far
  above any observed solve) so that the stressed scenarios reproduce bit for
  bit, and rerun those cells.
* Hybrid `ppo_ls` policy: learned assignment followed by local search.
* A deferral action (hold an order for the next decision) to let the agent
  batch deliveries.
* Longer training with the same seeded, worker-count-independent trainer, and
  a learning-curve benchmark.
* An optional LLM explanation of a comparison (Anthropic SDK behind a flag),
  never on the evaluation path.
* Real road networks via OSM distance matrices as a drop-in `TravelModel`.
