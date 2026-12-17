# Replay-Q2 checkpoint selection

Each checkpoint faced 500 validation throws with seeds 0–499 and random delays of 0–4 steps. The earliest checkpoint with the most catches wins. The 95% Wilson intervals refer to individual checkpoints and do not adjust for selection.

## Main run

| Stage | Environment steps | Caught | Rate | 95% CI | Mean return |
|---|---:|---:|---:|---:|---:|
| Q2 stage 1 | 204,800 | 117/500 | 23.4% | 19.9%–27.3% | 17.34 |
| Q2 stage 1 | 409,600 | 168/500 | 33.6% | 29.6%–37.9% | 29.54 |
| Q2 stage 1 | 614,400 | 157/500 | 31.4% | 27.5%–35.6% | 26.02 |
| Q2 stage 1 | 819,200 | 235/500 | 47.0% | 42.7%–51.4% | 42.07 |
| Q2 stage 1 | 1,024,000 | 202/500 | 40.4% | 36.2%–44.8% | 35.32 |
| Q2 stage 2 | 1,228,800 | 312/500 | 62.4% | 58.1%–66.5% | 61.75 |
| Q2 stage 2 | 1,433,600 | 332/500 | 66.4% | 62.1%–70.4% | 65.60 |
| Q2 stage 2 | 1,638,400 | 322/500 | 64.4% | 60.1%–68.5% | 64.05 |
| Q2 stage 2 **(picked)** | 1,843,200 | 397/500 | 79.4% | 75.6%–82.7% | 81.50 |
| Q2 stage 2 | 2,048,000 | 359/500 | 71.8% | 67.7%–75.6% | 71.74 |
| Q2 stage 3 | 2,252,800 | 339/500 | 67.8% | 63.6%–71.7% | 66.77 |
| Q2 stage 3 | 2,457,600 | 349/500 | 69.8% | 65.6%–73.7% | 69.79 |
| Q2 stage 3 | 2,662,400 | 320/500 | 64.0% | 59.7%–68.1% | 62.65 |
| Q2 stage 3 | 2,867,200 | 317/500 | 63.4% | 59.1%–67.5% | 61.09 |
| Q2 stage 3 | 3,072,000 | 337/500 | 67.4% | 63.2%–71.4% | 67.13 |

## Follow-up runs

Four branches restored the same 1,843,200-step training state with 397/500 catches. The first row tracks the main run through its restart at 2,048,000 steps. The other rows restarted the simulator at the selected step. All use training seed 1.

| Run | 2,048,000 | 2,252,800 | 2,457,600 |
|---|---:|---:|---:|
| Main Q2 | 71.8% | 67.8% | 69.8% |
| Restart | 72.4% | 68.6% | 62.6% |
| Actor half | 64.8% | 68.6% | 59.2% |
| Critic half | 64.2% | 61.0% | 60.4% |
| Q4 | 66.0% | 62.4% | 52.4% |

Restart retains the Q2 hyperparameters. Actor half and Critic half lower just the named learning rate from 0.0003 to 0.00015. Q4 changes the actor and temperature update interval from two to four critic updates.

![Training and validation](training_curves.png)
