# exp08 results: SAC in place of PPO

Made by `tools/exp08_report.py`. Test throws 10000-14999, every controller on the same throws and the same per-throw delays; paired exact McNemar tests.


## No delay

| Controller | Catch | 95% CI | Only SAC2 caught | Only this caught | p (vs SAC2) |
|---|---|---|---|---|---|
| Classical (classical_multi) | 99.8% | 99.6%-99.9% | 8 | 517 | 2.5e-141 |
| RL1 (PPO, trained no delay) | 99.8% | 99.6%-99.9% | 4 | 514 | 7e-147 |
| RL2 (PPO, trained delay 0-4) | 99.3% | 99.1%-99.5% | 26 | 512 | 3.1e-118 |
| **SAC2 (SAC, trained delay 0-4)** | **89.6%** | 88.7%-90.4% | | | |

## Delay 0-4

| Controller | Catch | 95% CI | Only SAC2 caught | Only this caught | p (vs SAC2) |
|---|---|---|---|---|---|
| Classical (classical_multi) | 85.3% | 84.3%-86.2% | 312 | 966 | 4.5e-78 |
| RL1 (PPO, trained no delay) | 68.1% | 66.8%-69.4% | 792 | 588 | 4.4e-08 |
| RL2 (PPO, trained delay 0-4) | 94.0% | 93.3%-94.6% | 105 | 1195 | 1.1e-234 |
| **SAC2 (SAC, trained delay 0-4)** | **72.2%** | 70.9%-73.4% | | | |

By delay (steps of 40 ms):

| Controller | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Classical (classical_multi) | 99.8% | 97.2% | 89.8% | 76.3% | 64.7% |
| RL1 (PPO, trained no delay) | 99.8% | 96.5% | 78.1% | 47.3% | 22.3% |
| RL2 (PPO, trained delay 0-4) | 98.8% | 98.8% | 96.9% | 92.3% | 83.9% |
| SAC2 (SAC, trained delay 0-4) | 89.7% | 86.9% | 77.3% | 61.9% | 47.1% |
| throws | 981 | 980 | 998 | 983 | 1058 |

## Delay 0-7

| Controller | Catch | 95% CI | Only SAC2 caught | Only this caught | p (vs SAC2) |
|---|---|---|---|---|---|
| Classical (classical_multi) | 67.1% | 65.8%-68.4% | 471 | 982 | 1.2e-41 |
| RL1 (PPO, trained no delay) | 47.4% | 46.0%-48.8% | 962 | 486 | 2.2e-36 |
| RL2 (PPO, trained delay 0-4) | 80.7% | 79.6%-81.8% | 154 | 1343 | 4.6e-237 |
| **SAC2 (SAC, trained delay 0-4)** | **56.9%** | 55.5%-58.3% | | | |

By delay (steps of 40 ms):

| Controller | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| Classical (classical_multi) | 99.8% | 97.4% | 90.1% | 77.4% | 65.0% | 51.6% | 34.9% | 22.2% |
| RL1 (PPO, trained no delay) | 99.8% | 97.6% | 78.3% | 47.2% | 21.9% | 14.1% | 11.6% | 9.4% |
| RL2 (PPO, trained delay 0-4) | 98.4% | 98.5% | 96.5% | 92.1% | 84.9% | 71.1% | 58.0% | 46.9% |
| SAC2 (SAC, trained delay 0-4) | 90.8% | 85.9% | 76.6% | 61.6% | 46.8% | 38.4% | 31.2% | 24.8% |
| throws | 617 | 619 | 637 | 623 | 635 | 589 | 628 | 652 |
