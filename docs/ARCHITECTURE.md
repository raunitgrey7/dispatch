# Architecture

`dispatch` is a small system with four layers. Each layer depends only on the
layers below it, and the simulator depends on nothing but the scenario
configuration.

```
+-----------------------------------------------------------------------+
|  dispatch.api         FastAPI routes, middleware, static dashboard     |
+-----------------------------------------------------------------------+
|  dispatch.bench       benchmark harness, Markdown report, quality gate |
|  dispatch.eval        runner, paired statistics, determinism, sweeps   |
|  dispatch.train       PPO trainer (seeded, worker-count independent)   |
+-----------------------------------------------------------------------+
|  dispatch.policies    nearest, greedy, local_search, ortools, ppo      |
+-----------------------------------------------------------------------+
|  dispatch.sim         travel, demand, plan, world, features, env       |
|  dispatch.config      ScenarioConfig and the what-if registry          |
+-----------------------------------------------------------------------+
```

## Simulator (`dispatch.sim`)

The world is a discrete-event simulation of a same-day delivery operation.
Parcels are prepared at stores (depots), vans pick them up there and deliver
them to customers before a promised time.

| module | responsibility | why it is separate |
|---|---|---|
| `travel.py` | road distance (circuity factor), time-of-day speed table, lognormal travel noise | the planner evaluates tens of thousands of legs per episode; the per-minute speed table keeps that cheap |
| `demand.py` | the order stream: NHPP arrivals by thinning, Gaussian-mixture locations, promised lead times, lognormal handover times | drawn once per episode from the seed, so every policy sees the same customers (common random numbers) |
| `plan.py` | `Stop`, `Anchor`, `PlanContext.evaluate`, `schedule`, `best_insertion` | the one place that defines planned cost; every policy inserts through it, so policies differ only in decisions |
| `world.py` | event loop, vehicle state machine, `Assign`/`Replan` decisions, plan validation, replay data | the single source of truth for what actually happened |
| `metrics.py` | `EpisodeMetrics` | the definitions the README quotes |
| `features.py` | the per-vehicle and global observation at a decision | shared by greedy (one column) and PPO (all columns) |
| `env.py` | `DispatchEnv(gymnasium.Env)` | the RL interface: one step per order arrival |

### Event loop

Three event kinds live on a heap ordered by `(time, kind, sequence)`:
`VEHICLE_ARRIVE`, `VEHICLE_DONE` and `ORDER`. Vehicle events sort before order
events at equal times so that the state a policy sees is always "after
everything that happened up to now". The sequence number makes ties
deterministic.

A vehicle is `idle`, `travelling` or `servicing`. Its `plan` is a list of
stops; when it is travelling to or servicing `plan[0]`, that stop is
*committed* and cannot be changed by any decision. The rest of the plan (the
*remainder*) is what policies rewrite. The `anchor` of a vehicle is the state
right after its committed stop completes: position, time and load. All
planning starts from the anchor.

### Decisions

At every order arrival the world pauses and the policy returns one of:

* `Assign(vehicle)`: the world inserts the order's pickup and delivery into
  that vehicle's remainder at the cheapest capacity-feasible position
  (`PlanContext.best_insertion`, deterministic tie-break to the earliest
  positions).
* `Replan(routes)`: a complete new remainder for every vehicle. The world
  validates it: every open order appears exactly once with pickup before
  delivery on the same vehicle, parcels already on board stay on their
  vehicle, committed stops are untouched, no return stops, capacity holds
  along the route. A policy cannot cheat; invalid plans raise
  `InvalidPlanError`.

Then the world runs until the next arrival or until the heap is empty (every
order delivered and every van back at a depot).

### Randomness

```
seed -> default_rng([seed, 101])       order stream (arrivals, locations, promises, handover times)
seed -> default_rng([seed, 211, v])    travel noise for vehicle v, consumed in leg order
```

Policies never touch a random stream (the PPO policy is argmax at evaluation).
Consequently the same seed gives the same customers to every policy, and the
same trajectory to the same policy; `dispatch.eval.determinism` checks the
latter with a SHA-256 digest of the event trace in-process and in a fresh
interpreter.

## Policies (`dispatch.policies`)

All policies implement `Policy.decide(world, order) -> Assign | Replan`.

* `nearest`: closest vehicle (by anchor) takes the order and appends it. The
  naive dispatcher; shows what planning is worth.
* `greedy`: cheapest insertion over all vehicles. The industry baseline and
  the reference for every paired comparison.
* `local_search`: greedy insertion, then relocate (move one not-yet-loaded
  order to the cheapest place in any route) and 2-opt (segment reversal that
  keeps pickup before delivery) passes over the whole fleet plan, bounded by
  a count of insertion evaluations so that it stays deterministic.
* `ortools`: greedy insertion as a warm start, then OR-Tools guided local
  search on a pickup-and-delivery model with soft delivery deadlines, a load
  dimension and per-vehicle start nodes. Stops after a fixed number of
  solutions, which is deterministic; a 5 s time limit is a safety net, and
  where it binds (the overloaded scenarios) the plan depends on machine
  speed.
* `ppo`: `DispatchNet`, a permutation-equivariant actor-critic. Each vehicle
  row goes through a shared encoder; the actor logit is a greedy prior
  (minus a scale times the normalised insertion cost) plus a zero-initialised
  residual, so training starts exactly at greedy. The critic pools the vehicle
  embeddings with the global features.

`registry.py` builds policies by name and is the only module that knows
`ortools` and the checkpoint are optional.

## Evaluation (`dispatch.eval`, `dispatch.bench`)

`runner.run_episode` simulates one (scenario, policy, seed) and records the
metrics, decision latency and the trajectory digest. `paired.py` holds the
statistics (bootstrap interval of the mean paired difference, sign-flip
permutation p-value, win rate, effect size). `sweep.py` runs the grid, in
processes when asked, and returns results in a canonical order regardless of
the degree of parallelism. `bench/__init__.py` ties it together, writes
`benchmarks/results.json` and `results.md`, and `bench/gate.py` compares the
results with `benchmarks/thresholds.json`.

## Training (`dispatch.train`)

`ppo_train.py` collects whole episodes (each seeded on its own, so a pool of
workers yields the same batch as a single process), computes GAE, and runs
clipped PPO over shuffled minibatches from a seeded generator. Training,
validation and evaluation seeds are disjoint ranges (100000+, 5000+, 1000+).
The checkpoint is a plain `state_dict` plus metadata and loads with
`weights_only=True`.

## API and dashboard (`dispatch.api`)

`create_app()` wires a `DispatchService` (policy cache, bounded replay store),
middleware (request id, JSON access log, Prometheus registry per app, API-key
check for `/api/*` when `APP_API_KEY` is set) and the routes:

| route | purpose |
|---|---|
| `GET /health`, `GET /metrics` | liveness and Prometheus text format (always open) |
| `GET /api/scenarios`, `GET /api/policies` | what can be run |
| `POST /api/episodes`, `GET /api/episodes/{id}`, `GET /api/episodes/{id}/replay` | run one seeded episode, fetch its metrics and the replay payload |
| `POST /api/compare` | paired comparison of two policies on the same seeds |
| `POST /api/whatif` | one policy across several scenarios |
| `GET /` | the dashboard (vanilla JS, no build step) |

The dashboard calls these routes, draws the replay on a canvas (depots,
customers coloured by state, vans interpolated along their legs) and shows the
paired comparison as interval plots with a per-seed table.

## Data flow of one benchmark run

```
scenarios x policies x seeds
        |  sweep (processes)
        v
EpisodeResult[]  ---> summarise (means + bootstrap CIs) ---> results.json
        |------------> paired_against_baseline (vs greedy) --^     |
        |------------> determinism_gate per policy ----------^     v
                                                             results.md -> README tables
                                                             gate.py <- thresholds.json
```
