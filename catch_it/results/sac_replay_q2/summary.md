# Replay-Q2 test results

## Random delay from 0 to 4 steps

Each controller faced the same 5,000 throws, seeds 10000–14999. Each throw had one delay. The intervals are 95% Wilson intervals. The two-sided exact McNemar tests compare the discordant pairs with SAC. The p-values are descriptive and unadjusted.

| Controller | Caught | Rate | 95% CI | SAC only | Other only | p |
|---|---:|---:|---:|---:|---:|---:|
| SAC Replay-Q2 | 3,842/5,000 | 76.84% | 75.7%–78.0% | — | — | — |
| PPO (RL2) | 4,699/5,000 | 93.98% | 93.3%–94.6% | 66 | 923 | 3.96e-194 |
| Classical | 4,263/5,000 | 85.26% | 84.3%–86.2% | 318 | 739 | 3.39e-39 |
| PPO (RL1) | 3,405/5,000 | 68.10% | 66.8%–69.4% | 841 | 404 | 8.68e-36 |

### Catch rate by assigned delay

| Controller | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| SAC Replay-Q2 | 94.19% | 90.41% | 82.97% | 66.94% | 51.61% |
| PPO (RL2) | 98.78% | 98.78% | 96.89% | 92.27% | 83.93% |
| Classical | 99.80% | 97.24% | 89.78% | 76.30% | 64.74% |
| PPO (RL1) | 99.80% | 96.53% | 78.06% | 47.30% | 22.31% |
| Throws per controller | 981 | 980 | 998 | 983 | 1058 |

## Fixed delays from 0 to 7 steps

Each of the 256 seeds from 30000 to 30255 appears at every delay for all three controllers. The intervals below describe a single delay. The range averages give each delay equal weight. Throws are repeated across delays, so we do not pool them as independent samples for intervals.

![Paired action delay sweep](sweep/delay_comparison.png)

| Delay | Time | SAC catches | SAC rate | SAC 95% CI | PPO (RL2) | Classical |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 ms | 237/256 | 92.58% | 88.7%–95.2% | 98.44% | 99.61% |
| 1 | 40 ms | 227/256 | 88.67% | 84.2%–92.0% | 98.44% | 97.66% |
| 2 | 80 ms | 210/256 | 82.03% | 76.9%–86.2% | 95.31% | 87.89% |
| 3 | 120 ms | 171/256 | 66.80% | 60.8%–72.3% | 92.58% | 77.34% |
| 4 | 160 ms | 128/256 | 50.00% | 43.9%–56.1% | 85.94% | 69.14% |
| 5 | 200 ms | 87/256 | 33.98% | 28.5%–40.0% | 71.48% | 56.25% |
| 6 | 240 ms | 78/256 | 30.47% | 25.2%–36.4% | 61.33% | 40.62% |
| 7 | 280 ms | 66/256 | 25.78% | 20.8%–31.5% | 49.22% | 27.34% |

| Delay range | SAC | PPO (RL2) | Classical |
|---|---:|---:|---:|
| 0–4 | 76.02% | 94.14% | 86.33% |
| 5–7 | 30.08% | 60.68% | 41.41% |
| 0–7 | 58.79% | 81.59% | 69.48% |

See [protocol and interpretation](README.md) and [checkpoint selection](validation.md).
