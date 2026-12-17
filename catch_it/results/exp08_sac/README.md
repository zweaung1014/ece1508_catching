# exp08: SAC in place of PPO

Author: Zwe Min Htet Aung. Written on 2026-12-15, before the run; a results section is added after it.

## Why

In exp06, the PPO policy trained with an action delay of 0–4 steps (**RL2**) caught 94.0% of the test throws under
that delay, against 85.3% for `classical_multi` (McNemar p = 4e-74). The policy trained without delay (**RL1**,
exp05) caught 68.1%. The professor asked whether this is **specific to PPO**. exp08 trains a different, widely used
RL algorithm, **SAC** (Soft Actor-Critic, off-policy, maximum entropy), in exactly RL2's setting, and tests it
exactly as RL1 and RL2 were tested. Only the learning algorithm changes.

## Setting: what stays the same as RL2

- **Env:** exp06's.
  - Ball noise: position 5–20 mm and velocity 0.1–0.4 m/s, std drawn per throw.
  - PID gains ×0.75–1.25, no wind or drag.
  - Training delay of 0–4 control steps (40 ms each), drawn per throw.
  - The delay is set per run with `--act_delay` (`1,2,3,4,5` means 0–4 steps), not taken from
    `configs/env/DcmmCfg.py`. On `jordyn-results` that file says 0–7 (`[1..8]`). RL1 and RL2 were both trained and
    tested on 0–4: their JSONs in `results/project_results/` record `[1, 2, 3, 4, 5]`.
- **Observation:** the same 35 numbers in the same order as PPO's `obs2tensor`, one frame, normalized by a running
  mean/std.
- **Action:** the same 5 actions in [-1, 1].
- **Reward:** the same, scaled by ×0.1 as PPO's `reward_scale_value`.
- **Network:** 256-128 hidden units with ELU, as PPO.
- **Training:** gamma 0.99, 16 parallel envs, training seed 1.
- **Checkpoint choice:** validation throws 0–499 (delay 0–4); highest catch rate wins, and a tie goes to the earlier
  snapshot (`validate_checkpoints.py`, as exp05–07).
- **Test:** throws 10000–14999, the same as RL1 and RL2, run once per setting with the deterministic action (SAC's
  tanh(mean), as PPO's mean action).

## What differs

| | RL2 (PPO, exp06) | SAC2 (exp08) |
|---|---|---|
| Algorithm | Pengze's PPO (on-policy) | stable-baselines3 2.4.1 SAC (off-policy, twin critics, entropy weight tuned automatically) |
| Training budget | 25M env steps (~8 h) | **10M env steps** (~7.7 h) |
| Settings | tuned over exp03–06 | SB3 defaults: lr 3e-4, batch 256, buffer 1M, tau 0.005; plus `learning_starts` 20k, 4 gradient steps per 16 transitions |

- **The budget and the 4 gradient steps were fixed from a speed test before training:** 360 env steps/s at 4
  gradient steps, against 410 at 2.
- **For an equal-steps view,** `training_curves.png` puts SAC's validation curve next to PPO's exp06 validation curve
  on the same 500 validation throws. In exp06, PPO passed `classical_multi` on validation from ~9M steps.

## Checks before training (done 2026-12-15)

- **The modified `eval_catch.py` (`--act_delay`, `--controller sac`) reproduces every earlier run.** Each run was
  re-run on this machine:
  - outcome and catch/miss identical on all 5000 throws for RL1, RL2 and `classical_multi`, with no delay and with
    0–4;
  - the same for Jordyn's 0–7 runs of RL2 and `classical_multi`.
  - RL2's runs differ from Jordyn's files only in small trajectory details (return, hoop travel) on 73 of 5000
    throws, never in outcome. They are bit-identical to the original exp06 run on this machine, so the difference
    is the machine, not the code.
- **`tests/test_sac.py`:**
  - the same 35-number frame as PPO;
  - the evaluated SAC action equals stable-baselines3's own `predict`;
  - `--act_delay` sets the delay without changing the throws.

## Pipeline (`run_exp08.sh`)

1. **Checks:** `tests/test_sac.py`, and RL1 on 0–4 must reproduce `project_results/rl1_delay.csv`.
2. **Sanity gate** (as exp05/06): SAC with the aim point visible, delay 0–4, 2M steps, must catch ≥50% of
   validation throws 0–199. Otherwise the pipeline stops (the SAC setup, not the task, would be at fault).
3. **RL1 on delay 0–7** (new; RL2 and `classical_multi` on 0–7 are Jordyn's exp06 `rl_rl` and `classical_multi`
   runs).
4. **Train SAC2:** 10M steps, a snapshot every 1M.
5. **Validate** every snapshot on throws 0–499 (delay 0–4), plus `classical_multi` on the same throws. Pick one.
6. **Freeze the pick** as `sac_policy.zip` and `sac_policy.norm.npz`.
7. **Test once** on throws 10000–14999:
   - `sac_nodelay` (no delay);
   - `sac_delay04` (0–4, comparable to `rl2_delay` and `rl1_delay`);
   - `sac_delay07` (0–7).
8. **Summary:** `tools/exp08_report.py` writes `summary.md` and `training_curves.png`.

## Decision rules (fixed before the run)

All tests are paired exact McNemar tests on the same throws, at p < 0.05.

1. **Main question, delay 0–4 test (SAC2 vs RL2):**
   - SAC2 not significantly worse than RL2, **and** significantly better than `classical_multi`: "the RL result is
     not specific to PPO."
   - SAC2 significantly better than `classical_multi` but significantly worse than RL2: "SAC also beats the
     delay-blind classical catcher, but tuned PPO does better."
   - SAC2 not significantly better than `classical_multi`: "standard SAC (one seed, 10M steps, untuned) did not
     reproduce PPO's result." This is a weaker statement than "it is PPO-specific": PPO's settings were tuned over
     four experiments, SAC's were not.
2. **Delay 0–7** (beyond the training range of 0–4) and **no delay:** reported the same way, as secondary results.
3. Nothing is re-tuned or re-trained after the test.

## Caveats known in advance

- **One training seed.** exp07 found PPO seeds landing between 93.4% and 95.0%, so a gap of ~1 point between SAC2
  and RL2 is within seed-to-seed spread.
- **Unequal budgets.** SAC gets 10M steps and PPO had 25M. The validation curves show both at equal steps.
- **The classical reference is `classical_multi`, which ignores the delay.** exp07's delay-aware `classical_cmd`
  (94.6%) was tested on other throws (20000–24999) and is not part of this comparison.

## Results (added 2026-12-16, after the run)

**How the run went.** The first launch (2026-12-15 18:16) finished stages 1–3 and was stopped at 3.8M training steps
because the computer had to be turned off (`interim_3M.md`). The pipeline was relaunched unchanged on 2026-12-16
09:18: stages 1–3 were skipped as done, and training started again from step 0 (the replay buffer was not saved,
so it could not resume). The relaunched run's 3M snapshot gave exactly the same validation result as the first
launch's (46.4%), so the two launches are the same run. The code in this commit is the code at launch
(`outputs/exp08_pipeline/code_at_launch.tar.gz`).

**Checks.** `tests/test_sac.py` passed; RL1 on delay 0–4 reproduced `project_results/rl1_delay.csv` exactly; the
sanity gate passed (99.5% on throws 0–199 with the aim point visible, `sanity.txt`).

**SAC peaked at 1M steps and then got worse** (`validation.md`, `training_curves.png`). Validation throws 0–499,
delay 0–4:

| Steps | 1M | 2M | 3M | 4M | 5M | 6M | 7M | 8M | 9M | 10M |
|---|---|---|---|---|---|---|---|---|---|---|
| SAC2 | **72.6%** | 66.0% | 46.4% | 45.4% | 44.6% | 43.8% | 38.6% | 43.8% | 40.2% | 42.2% |
| RL2 (PPO, exp06) | 26.0% | 36.6% | 50.8% | 56.0% | 65.2% | — | 81.0% | 85.0% | 91.4% | 90.8% |

`classical_multi` caught 85.0% of the same throws. The training catch rate (stochastic policy) shows the same
shape: 74.5% at 1.1M steps, 41.5% at 10M. Over the same span the entropy weight rose from ~0.003 to ~0.008, the
actor loss rose from about −4.2 to −0.6 (the critics' value of the policy's actions fell), and ball-hits-robot
outcomes rose from ~5% to ~18% of training episodes. The cause was not investigated (nothing is re-run after the
test). The picked checkpoint, by the rule, is **the 1M snapshot** (`picked.txt`).

**Test throws (10000–14999), paired exact McNemar against SAC2** (`summary.md`):

| Setting | SAC2 | RL2 (PPO) | `classical_multi` | RL1 (PPO, no delay) |
|---|---|---|---|---|
| No delay | 89.6% | 99.3% (p = 3e-118) | 99.8% (p = 3e-141) | 99.8% (p = 7e-147) |
| **Delay 0–4** | **72.2%** | **94.0%** (p = 1e-234) | **85.3%** (p = 5e-78) | 68.1% (p = 4e-8) |
| Delay 0–7 | 56.9% | 80.7% (p = 5e-237) | 67.1% (p = 1e-41) | 47.4% (p = 2e-36) |

SAC2 by delay on the 0–4 test (0 / 1 / 2 / 3 / 4 steps): 89.7 / 86.9 / 77.3 / 61.9 / 47.1%, against RL2's
98.8 / 98.8 / 96.9 / 92.3 / 83.9% and `classical_multi`'s 99.8 / 97.2 / 89.8 / 76.3 / 64.7%.

**Decision rules.**
1. Delay 0–4: SAC2 is significantly worse than `classical_multi` (72.2% vs 85.3%, p = 5e-78) and than RL2. By the
   rule fixed before the run: **"standard SAC (one seed, 10M steps, untuned) did not reproduce PPO's result."**
2. Secondary settings agree: SAC2 is significantly below RL2 and `classical_multi` with no delay and with 0–7. It
   is above RL1 only where RL1 was never trained for the delay (0–4 and 0–7).

**What it says:**
- **The RL win in exp06 did not carry over to an off-the-shelf SAC.** SAC2 trails the delay-blind classical
  catcher by 13 points and RL2 by 22 points at delay 0–4.
- **SAC did learn the task partly, and learned something about the delay.** It beats RL1 (no-delay PPO) under
  delay, and it falls off less steeply with delay than RL1 does. But it never became accurate: even with no delay
  it misses 10% of throws that every other controller catches.
- **The failure is instability, not slow learning.** At 1M steps SAC was well ahead of PPO (72.6% vs 26.0%), then
  declined for the remaining 9M steps while PPO kept improving. So the answer to "is it PPO-specific?" is not a
  clean yes: SAC with default settings could not keep what it learned on this task, and PPO (tuned over exp03–06)
  could.
- **This is a weaker claim than "the result is PPO-specific"** (see the rule): one seed, untuned SB3 defaults, and
  a picked snapshot from early in training. Settings known to matter for SAC stability (learning rate, gradient
  steps per transition, target entropy, reward scale) were not varied.

## Files

- `summary.md`, `training_curves.png`, `training_curves_val.csv`: test tables and SAC vs PPO validation curves.
- `validation.md`, `picked.txt`: every snapshot on the validation throws, and the pick.
- `sac_policy.zip`, `sac_policy.norm.npz`: the frozen SAC2 policy (1M snapshot) and its input normalization.
- `sac_nodelay.*`, `sac_delay04.*`, `sac_delay07.*`: per-throw test results. `rl1_delay07.*`: RL1 on delay 0–7.
- `training_progress.csv`, `sanity_progress.csv`, `sanity.txt`: training logs of SAC2 and of the sanity run.
- `pipeline.log`, `STATUS`: the pipeline's log (both launches).
- `interim_3M.md`: the note written when the first launch was stopped; superseded by this section.
- Reference results for RL1, RL2 and `classical_multi` are in `results/project_results/` (no delay, 0–4) and
  `results/exp06_ball_noise_delay/` (Jordyn's 0–7 runs).
