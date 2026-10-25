# Benchmark results

Generated 2026-10-25T01:18:28+00:00 at commit `6626ab4` with `python -m dispatch.bench --seeds 30 --jobs 3`.
Seeds 1000 to 1029 (30 episodes per cell), mode `full`, wall time 5378 s.

Means over the evaluation seeds. The cost column is kilometres driven plus late minutes; the comparison column is the mean paired difference in cost against greedy with its 95% bootstrap interval, both in cost units, and the difference relative to greedy's mean (negative is better).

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

### Determinism gate

| policy | runs | identical | result |
|---|---:|---|---|
| nearest | 3 | 1 distinct digest(s) | PASS |
| greedy | 3 | 1 distinct digest(s) | PASS |
| local_search | 3 | 1 distinct digest(s) | PASS |
| ortools | 3 | 1 distinct digest(s) | PASS |
| ppo | 3 | 1 distinct digest(s) | PASS |
