# exp08 interim finding: SAC vs PPO at equal training steps (training stopped early)

> **Superseded (2026-12-16):** the full run finished; see the Results section of `README.md`. SAC peaked at 1M
> steps (72.6% on validation) and then declined, so "about the same pace as PPO" held only near 3M steps. On the
> test throws SAC2 caught 72.2% at delay 0–4, below `classical_multi` (85.3%) and RL2 (94.0%).

Author: Zwe Min Htet Aung. Written 2026-12-15 22:40, while SAC2's training was at 3.8M of its planned 10M steps.
It was stopped because the computer had to be turned off. **This is not the final exp08 result.** The test
throws (10000–14999) were not used.

## Finding

**At equal training steps, SAC learns the delayed catching task at about the same pace as PPO.** Neither is
near the classical catcher yet at 3M steps; PPO only passed it from ~9M steps in exp06.

The table uses validation throws 0–499, with delay 0–4 (the training setting) and the deterministic action. Both
policies were trained in exp06's setting with the same inputs, actions, rewards and network size, and training
seed 1.

| Policy | Training steps | Validation catch | 95% CI |
|---|---|---|---|
| **SAC2** (SAC, exp08) | 3M | **46.4%** (232/500) | 42.1–50.8% |
| RL2 (PPO, exp06) | 3M | 50.8% | 46.4–55.2% |
| RL2 (PPO, exp06) | 4M | 56.0% | 51.6–60.3% |
| RL2 (PPO, exp06), final pick | 19M | 95.2% | |
| `classical_multi` | — | ~85% | |

- **SAC and PPO at 3M overlap:** the CIs overlap, and the 4-point gap is within the noise of 500 throws.
- **SAC's training catch rate** (stochastic policy, last 400 episodes) was 54–56% at 3.4–3.8M steps.
- **SAC passed the aim-point sanity check** (`sanity.txt`): 99.5% on throws 0–199 after 2M steps, as PPO did in
  exp06 (99.5%).

## What this does and does not show

- **It shows:** SAC is not slower to learn this task than PPO over the first 3M steps. So nothing so far suggests
  that RL's progress here depends on PPO.
- **It does not show** whether fully trained SAC beats the classical catcher under delay as RL2 did (94.0% vs
  85.3% on the test throws). That needs the full run (10M steps, checkpoint picked on validation, test run once).

## Files

- **SAC2 run:** `outputs/sac_exp08/2026-12-15/19-51-10/`. Snapshots at 1M, 2M and 3M are in `nn/`; the training
  log is `outputs/sac_exp08/train.log`.
- **3M validation result:** `outputs/exp08_peek/peek/sac.csv` and `.json`.
- **PPO curve:** `results/exp06_ball_noise_delay/training_curves_val.csv`.
- **RL1 on delay 0–7** (made in this run's stage 3): `rl1_delay07.csv`, 47.4% on the test throws. For
  comparison, RL2 is at 80.7% and `classical_multi` at 67.1% (Jordyn's exp06 runs).
