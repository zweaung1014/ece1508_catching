# exp07: RL against classical catchers that handle the action delay

Author: Zwe Min Htet Aung. Written on 2026-11-24, before the run; the results section is added after it.

## Why

In exp06, RL (94.0%) beat `classical_multi` (85.3%) with a 0–4 step action delay (McNemar p = 4e-74). But
`classical_multi` was never designed for delay. It steers from the measured hoop position. Under delay the hoop lags
the commands that are still in the pipeline, so the catcher re-sends the same move every step and overshoots.
`classical_perfect`, which knows the ball's exact path, also dropped to 60% at 4 steps, so the loss is in how the
hoop is steered, not in the ball prediction. exp06 therefore shows only that RL beats a classical catcher that
ignores delay.

exp07 asks the stronger question: **does RL still beat the classical method when the classical catcher handles the
delay?** It also trains RL with two more seeds, to check that training reliably reaches a policy this good.

## Setting

- **Env:** exp06's, unchanged (`configs/env/DcmmCfg.py`).
  - Ball position noise 5–20 mm and velocity noise 0.1–0.4 m/s, std drawn per throw.
  - Action delay of 0–4 control steps (0–160 ms), drawn per throw.
  - PID gains ×0.75–1.25. No wind, drag or torque noise.
- **Test throws:** seeds 20000–24999. These are fresh: exp05 and exp06 tested on 10000–14999, and the delay-handling
  catchers were designed after seeing exp06's results there.
- **Validation throws:** seeds 0–499, the same as exp05/06. Every choice (classical settings, RL checkpoints, the best
  fair classical catcher) is made on these, before the test.

## Controllers

| Name | What it does | Fair against RL? |
|---|---|---|
| `rl` | exp06's frozen policy (training seed 1), not retrained | — |
| `rl_s2`, `rl_s3` | exp06's code and PPO settings, training seeds 2 and 3, 25M steps each | — |
| `classical_multi` | exp03–06 catcher, ignores delay | yes (reference) |
| `classical_cmd` | `classical_multi`, but steers from the hoop pose it already commanded, so each move is sent once. Needs no knowledge of the delay. | yes |
| `classical_predict` | `classical_cmd`, plus its catch-point planning allows for a delay from the robot's spec (`ClassicalCfg.assumed_delay_steps`, tuned within the 0–4 step range) | yes |
| `classical_known_delay` | `classical_predict` told each throw's true delay | **no**: RL cannot see the delay. A ceiling for what knowing it is worth |
| `classical_perfect`, `classical_single`, `oracle`, `random` | as in exp06 | references |

**Fairness notes:**
- The delay-handling catchers read their own last command (the IK target their previous action produced). Any real
  controller knows what it last commanded. It tells them nothing about the ball or the delay.
- RL sees one frame plus its previous action. The classical catchers also keep every ball reading since release,
  as in exp03–06.

`tests/test_classical_delay.py` checks the mechanism. On a 20 cm move under a 4-step delay, the command overshoots
by 0.0 cm when steered from the command, and by 12.9 cm when steered from the measured hoop. It also checks that
`classical_multi` is unchanged from exp06.

**Pilot** (200 validation throws, default settings, before tuning):

| Catcher | All throws | Delay 0 / 1 / 2 / 3 / 4 |
|---|---|---|
| `classical_multi` | 83.5% | 100 / 97 / 84 / 81 / 59% |
| `classical_cmd` | 94.0% | 100 / 97 / 92 / 97 / 85% |

`classical_predict` and `classical_known_delay` also caught 94.0% with default settings. RL picked 95.2% on exp06's
validation throws, so this will be close.

## Classical tuning (validation only)

`tools/tune_classical.py` runs a grid on seeds 0–499:
- hoop speed {0.8, 0.6, 1.0} m/s × settle time {0.1, 0.05, 0.2} s × commit time {0.15, 0.1, 0.25} s;
- for `classical_predict`, also assumed delay {2, 1, 3} steps.

`classical_multi` keeps its exp03 settings. `classical_known_delay` reuses `classical_predict`'s settings.

The **best fair classical catcher** is the one with the highest validation catch rate among `classical_multi`,
`classical_cmd` and `classical_predict`. A tie goes to the simpler catcher. Its name is written to `best_fair.txt`
before any test run. Picking the best of 109 settings flatters the validation numbers a little; the test throws
are fresh, so the test numbers are not affected.

## Decision rules (fixed before the run)

1. **Main question:** RL seed 1 (`rl`) against the best fair classical catcher on the test throws. RL "handles delay
   better than classical control" only if its catch rate is higher **and** the paired exact McNemar p < 0.05.
2. **Reliability:** report how many of the 3 seeds (`rl`, `rl_s2`, `rl_s3`) also beat it under the same rule.
   - 3 of 3: "RL handles delay better than classical control."
   - 1–2 of 3: "RL can, but training does not always get there."
   - 0 of 3, or no win in rule 1: "RL matches (or trails) a hand-designed delay fix, without anyone designing it."
3. Nothing is re-tuned after the test.

## Files

To be filled in after the run:
- `summary.md`: all tables, paired against the best fair classical catcher
- `classical_tuning.md`, `classical_tuned.json`, `best_fair.txt`: the tuning
- `validation.md`, `picked.txt`, `training_curves_s2.png`, `training_curves_s3.png`
- `figures/`
- `rl_policy.pth` (seed 1, copied from exp06), `rl_s2_policy.pth`, `rl_s3_policy.pth`
- one CSV and JSON per controller

## Reproduce

From `catch_it/`, on the commit recorded in `pipeline.log`: `bash run_exp07.sh`. The header of the script gives the
memory-capped launch command.
