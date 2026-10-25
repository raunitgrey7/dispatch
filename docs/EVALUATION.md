# Evaluation methodology

## What is being measured

A policy dispatches a fleet of vans over a ten-hour shift. Orders appear
during the day; each one must be picked up at its store and delivered to the
customer, ideally before the promised time. The policy's job is to decide,
at every order arrival, which van takes it (and optionally how every van's
remaining route should look).

Four headline metrics, as the spec asks for, plus the scalar every policy
optimises:

| metric | definition |
|---|---|
| on-time rate | share of orders whose delivery (arrival at the customer) is at or before the promised time |
| late minutes | sum over orders of max(0, delivery time minus promised time); the report also shows the 95th percentile per order |
| distance km | road kilometres driven by the whole fleet, including the final return to a depot |
| vehicle utilisation | driving plus handover time divided by fleet size times max(shift length, makespan); waiting at a store for a parcel counts as idle |
| cost | distance km times `distance_per_km` plus late minutes times `late_per_minute`; both weights are 1 in every shipped scenario, so one kilometre equals one late minute |

Decision latency (milliseconds per decision, mean and max) is measured for
every policy on the benchmark machine and reported next to the quality
metrics.

## The synthetic world and why it looks the way it does

Everything is generated from a seed; nothing is downloaded. The generators are
chosen to reproduce the first-order statistics of a real urban same-day
operation, and each parameter is in `ScenarioConfig` so a what-if scenario
can change it.

* **Arrivals**: a non-homogeneous Poisson process sampled by thinning. The
  intensity is a base load plus a midday peak and a stronger late-afternoon
  peak before the cut-off (`demand.intensity_shape`), scaled so that the
  expected number of orders per day is `expected_orders`. Demand in
  e-commerce and food delivery is strongly time-of-day dependent, and a
  Poisson process is the standard model for independent customers.
* **Locations**: a mixture of four Gaussian neighbourhoods (residential
  clusters) plus a 20 percent uniform background, clipped to the 10 km
  square. Demand is spatially clustered in every city; the clusters are
  what makes bundling deliveries worthwhile.
* **Stores**: each order is fulfilled from its nearest store. Parcels are
  ready `prep_minutes` (5) after ordering, so a van arriving early waits.
* **Promises**: 60, 90 or 120 minutes after ordering with probabilities 0.3,
  0.5, 0.2 (45/60/90 in the `tight_windows` scenario).
* **Travel**: straight-line distance times a circuity factor of 1.3 (the
  empirical ratio of road to Euclidean distance in cities lies between
  about 1.2 and 1.4). Speed is 24 km/h free flow, reduced during two
  commuting peaks (`travel.commute_shape`): at the peak a leg takes up to 35
  percent longer than in free flow. Realised travel times are the planned time times a lognormal factor
  with unit mean and sigma 0.15, so plans are unbiased but not exact. Policies
  plan with expected times; they learn the realised time of a leg only when it
  ends.
* **Service**: one minute per parcel at the store, a lognormal handover at the
  door with median 3 minutes (sigma 0.35). Planners use the mean.
* **Fleet**: six vans of capacity six parcels, starting at the stores in
  round-robin order.

The baseline demand level (200 expected orders) was chosen so that the
fleet is busy enough for decisions to matter but not overloaded: in the
benchmark, greedy delivers 91.4 percent of baseline orders on time at 80.8
percent utilisation. The overloaded regime is covered by the `surge` and
`fewer_vehicles` scenarios, where greedy's on-time rate falls to 66.6 and
41.0 percent.

## Scenarios

| name | change relative to baseline |
|---|---|
| `baseline` | two stores, six vans, about 200 orders |
| `surge` | expected orders 260 (plus 30 percent) |
| `fewer_vehicles` | four vans |
| `tight_windows` | promises of 45, 60 and 90 minutes |
| `traffic` | 18 km/h, 50 percent peak slowdown, travel noise sigma 0.3 |
| `third_depot` | a third store at the centre |

## Protocol

1. **Fixed evaluation seeds**: 1000 to 1029 (30 episodes) for every
   (scenario, policy) cell. Training uses seeds from 100000 upwards and
   model selection used seeds 5000 to 5019; the evaluation seeds were never
   used for any choice.
2. **Common random numbers**: the order stream and the travel-noise streams
   depend only on the seed, so two policies evaluated on the same seed face
   the same day. Comparisons are therefore made episode by episode.
3. **Paired statistics** (`dispatch.eval.paired`): for a metric and two
   policies A and B, d_i = A_i minus B_i on seed i. Reported: mean difference,
   95 percent percentile bootstrap interval of the mean (10000 resamples,
   seeded), two-sided sign-flip permutation p-value (10000 resamples), win
   rate (share of seeds with A strictly lower) and the paired effect size
   (mean over standard deviation of the differences). An interval that
   excludes zero is called significant; nothing is rounded up.
4. **Determinism gate** (`dispatch.eval.determinism`): each policy runs seed
   1000 on the baseline twice in-process and once in a fresh interpreter; the
   SHA-256 digests of the event traces must agree. The benchmark fails the
   gate otherwise.
5. **Quality gate** (`dispatch.bench.gate`): explicit thresholds in
   `benchmarks/thresholds.json`, checked in CI on the quick benchmark (6
   seeds, baseline and tight_windows) and locally on the full one.

## Reproducing the numbers

```
make bench                     # all scenarios, all policies, 30 seeds; writes benchmarks/results.json and results.md
make bench-quick               # the CI variant
uv run dispatch compare --scenario baseline --policy-a local_search --policy-b greedy --seeds 30
uv run dispatch determinism --scenario baseline --policy ortools --seed 1000
make train                     # retrain the PPO checkpoint with the exact command used for the shipped one
```

`benchmarks/results.json` records the command, seeds, git commit, library
versions and machine, so a table can always be traced to the run that
produced it. `tests/test_docs_numbers.py` fails if the README tables drift
from `results.json`.

## Known limits of the evaluation

* The world is synthetic. The generators are motivated above, but no real
  operator's data was used; absolute numbers describe this world, not a
  particular business.
* The OR-Tools model freezes the speed factor at the decision time and works
  in integer metres and tenths of a minute, while the simulator uses
  time-dependent speeds; the solver therefore optimises a slightly different
  cost than the one it is scored on.
* With 30 seeds the 95 percent interval of greedy's mean baseline cost is
  863.4 to 917.0 around a mean of 889.8; paired intervals are narrower
  because day-to-day variance cancels, but differences of a few percent can
  still be unresolved and are reported as such.
* The OR-Tools policy has a 5 s wall-clock safety limit per solve. In
  `fewer_vehicles` (22 of 30 episodes), `surge` (14) and `traffic` (7) at least
  one decision took 5 s or more, so those searches were probably cut by time
  rather than by the solution count, and those cells depend on machine speed
  and load. The determinism gate runs on the baseline, where the slowest
  OR-Tools decision took 986.1 ms.
* With six seeds (the CI quick mode) the sign-flip test cannot return a
  p-value below about 0.03 (2 of 64 sign patterns), so quick-mode p-values are
  floor values, not evidence of a weak effect.
* Decision latency depends on the machine; the values in the results file
  come from the laptop that ran the benchmark and are recorded with its
  platform string. Other builds were running on the same machine at the time,
  so the latencies are not a controlled measurement.
