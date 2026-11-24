# exp06: exp05 plus action delay

Author: Zwe Min Htet Aung

**Status:** done (2026-11-24). The two sections below, Results and Where to find everything, were added after the run. Every section from Why onward was written, and the protocol fixed, on 2026-11-23, before any exp06 result was seen; those sections are unchanged.

## Results (added 2026-11-24, after the run)

**RL beats the classical catcher. The delay did not break RL.** Test throws 10000–14999, each controller run once:

| Controller | Catch | 95% CI |
|---|---|---|
| **rl** (snapshot at 19M steps, picked on validation) | **94.0%** (4699/5000) | 93.3–94.6% |
| classical_multi | 85.3% (4263/5000) | 84.3–86.2% |
| oracle | 84.0% | 83.0–85.0% |
| classical_perfect (true ball state) | 82.9% | 81.8–83.9% |
| rl_nodelay (exp05's policy, trained without delay) | 68.1% | 66.8–69.4% |
| classical_single (one reading) | 26.1% | 24.9–27.4% |
| random | 5.1% | 4.5–5.7% |

- **Paired McNemar test against classical_multi:** 532 throws only RL caught, 96 only classical_multi caught, p = 4e-74. **Under the decision rule, RL beats the classical catcher.**
- **By delay** (`figures/catch_vs_delay.png`):

  | Delay (steps of 40 ms) | 0 | 1 | 2 | 3 | 4 |
  |---|---|---|---|---|---|
  | rl | 98.8% | 98.8% | 96.9% | 92.3% | 83.9% |
  | classical_multi | 99.8% | 97.2% | 89.8% | 76.3% | 64.7% |
  | classical_perfect | 99.8% | 98.2% | 88.8% | 69.5% | 59.8% |
  | rl_nodelay | 99.8% | 96.5% | 78.1% | 47.3% | 22.3% |
  | throws | 981 | 980 | 998 | 983 | 1058 |

  - **The more delay, the bigger RL's lead.**
  - The classical catchers do not correct for the delay, so their drop is not about reading the ball: even `classical_perfect` falls to 60%.
  - **Training with the delay is what helps.** exp05's policy, never trained with delay, matches the others at zero delay but falls to 22% at 4 steps.
- **The cost at zero delay** (after-the-run analysis, not part of the decision rule). On the 981 throws with no delay:
  - RL caught 98.8%, against classical_multi's 99.8% (12 vs 2 discordant throws, p = 0.013).
  - On the same throws, exp05's RL caught 99.7% (p = 0.035).
  - The policy cannot see the delay, so it plays it safe on every throw, and that costs about 1% when there is none.
- **Why exp03 and exp04 failed:** not because of the delay. With exp05's code and PPO settings, PPO learns the delayed task:
  - 99.5% on the aim-point check (`sanity.txt`);
  - 94.0% on the full task.

  exp04's RL already caught only ~10% on its zero-delay throws.
- **Caveat for the report:** the RL policy and classical_multi are equally blind to the delay, but only RL can learn to anticipate it. A classical catcher that knows the delay and plans that many steps ahead would be a stronger baseline. It was not tested.
- **One training seed.** RL did well, so the seed is not a worry for the "does delay break RL" question. A second seed would show how much the 94% varies from run to run.
- **Secondary measures,** not part of the decision rule (`figures/how_they_move.png`). Compared with classical_multi, RL has:
  - far fewer IK failures: 0.06 vs 1.61 per throw;
  - less hoop travel: 0.78 vs 0.97 m;
  - slightly smaller action changes: 0.86 vs 0.91.
- **Where RL misses** (`figures/misses_map.png`):
  - 56% of its misses were aimed more than 0.3 m to the side, where 18% of all throws land.
  - 82% had a delay of 3 or 4 steps, against 41% of all throws.
  - 92% of the misses are the ball hitting the floor.
- **Training** (`training_curves.png`, `figures/learning_curve.png`):
  - **No under-fitting:** above classical_multi's 85% on validation from ~9M steps.
  - **No over-fitting:** validation stays at or above the training catch rate throughout.
  - **Stable:** 91–95% on validation from 9M to 25M steps.
  - **Slower than exp05,** which reached 98% by 5M.
  - The KL stays near 0.02, below the 0.032 early-stop line. The exploration std ends at 0.17.
- **Plotting change after the run:** `plot_results.py` draws smaller miss markers when there are more than 50 misses, so the exp06 misses map is readable. exp05's figures are unchanged. Training, the checkpoint pick and the test run were not touched.

## Where to find everything

- **In git** (branch `larry-ball-noise`, folder `catch_it/results/exp06_ball_noise_delay/`):
  - this README;
  - `summary.md`, the full tables;
  - `figures/`, the report figures, including `catch_vs_delay.png`;
  - `training_curves.png`, every training signal;
  - `validation.md` and `picked.txt`;
  - `sanity.txt` and `sanity_curves.png`;
  - `rl_policy.pth`;
  - one CSV and one JSON per controller.
- **Only on the training machine** (git-ignored, under `catch_it/`):
  - `outputs/rl_exp06/2026-11-24/11-25-02/`: the run, with all snapshots in `nn/`, TensorBoard in `tb/`, `config.yaml` and `git.txt`;
  - `outputs/rl_exp06/train.log`;
  - `outputs/exp06_val/`: validation results per snapshot, plus classical_multi on the validation throws;
  - `outputs/exp06_sanity/`: the aim-point check run;
  - `pipeline.log` in this folder.
- **Redraw the figures:**
  - `python plot_results.py --exp exp06_ball_noise_delay --val_ref outputs/exp06_val/val_ref/classical_multi.json`

## Why

- **The question.** exp03 and exp04 (branch `larry-catch`) had an action delay of 0–4 control steps. RL caught about 10% there. exp05 removed the delay and RL caught 99.8%. Does adding the delay back break RL again?
- **Delay may not be what broke exp03/04.** In exp04, RL caught about 10% even on the 944 test throws with zero delay (`../exp04_goal_action/summary.md`, "Catch rate by action delay").
  - exp05 changed many things at once: Pengze's code, new PPO settings, and no wind, drag, torque noise, joint noise or delay.
  - exp06 adds back **only** the delay, so it measures what the delay alone does.
- **This time RL has room to win.** In exp04, `classical_multi` fell from 99% at zero delay to 51% at 4 steps, because it does not correct for the delay. In exp05 there was no room: every catcher was at 99.8%.

## The setting

| | exp06 | exp05 | exp03/04 (`larry-catch`) |
|---|---|---|---|
| Action delay, drawn per throw | **0–4 steps (0–160 ms), uniform** | none | 0–4 steps |
| Ball position noise std, drawn per throw | 5–20 mm | 5–20 mm | 5–20 mm |
| Ball velocity noise std, drawn per throw | 0.1–0.4 m/s | 0.1–0.4 m/s | 0.1–0.4 m/s |
| Arm joint / hoop reading noise | 0 | 0 | 0.001 rad / 1 mm |
| Torque noise | 0 | 0 | 10% |
| Air drag, wind | none | none | up to 35% speed loss/s, 0.04 N |
| PID gain scale per joint | 0.75–1.25 | 0.75–1.25 | 0.5–1.5 |
| Ball size and mass, throws, rewards, IK, observation (one frame, 35 numbers) | exp05's | | |

**What the delay does.** Each control step (40 ms), the policy's action becomes a joint target. With delay *d*, the arm's PID controller follows the target from *d* steps earlier.
- The delay buffer is Pengze's original code, the same as on `larry-catch`. Only `DcmmCfg.act_delay` changes, from `[1]` to `[1, 2, 3, 4, 5]` (buffer lengths).
- During a throw's first *d* steps the arm follows the first target. The ball is still held then (0.5–0.75 s).
- **The policy is not told the delay.** It also cannot see the targets still waiting in the buffer. `classical_multi` does not know or correct for the delay either.

**Same throws as exp05.** The delay is drawn after every other per-throw draw. So a test seed gets the same throw, ball, PID gains and ball noise levels as in exp05; only the delay is new. With a single delay value the draw uses no random numbers, so exp05's env is unchanged.
- `tests/test_delay.py` checks this, and checks that the arm follows the command from *d* steps ago.
- `tests/test_ball_noise.py` still checks that the env equals Pengze's env with the noise and the delay off.

**Pilot (validation throws 0–499 only).** `classical_multi` caught 85.0% overall. By delay it caught:

| Delay (steps) | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| `classical_multi` | 100% | 97% | 89% | 76% | 62% |

So the delay works as intended. Nothing was tuned on this.

## PPO settings

Unchanged from exp05 (`configs/train/DcmmPPO.yaml`):
- learning rate 3e-4, fixed;
- 512 × 16 envs = 8192 steps per update;
- minibatch 2048, 5 epochs;
- 25M training steps;
- **seed 1**.

## Expectation (written before the run)

- `classical_multi`: about 80–85% on the test throws (85% on validation), falling with the delay.
- `classical_perfect` will show how much of that drop remains even with the true ball state.
- RL cannot see the delay, so it can only learn behavior that works on average across delays.
  - It could still beat `classical_multi` by moving early or anticipating.
  - It could also collapse, as in exp03/04. That would point at the delay.
- `rl_nodelay` (exp05's policy, never trained with delay) will likely drop with the delay much as `classical_multi` does.

## Protocol

Same as exp05 (`run_exp06.sh`), with one added stage (3b):

1. **Smoke test:** 30K steps.
2. **Sanity gate** (`tools/sanity_aim_obs.py`), with the delay on:
   - The policy's `object.rel_pos3d` input is replaced by the throw's aim point. Train 2M steps, then score on validation throws 0–199.
   - **The pipeline stops below 50%**, as in exp05 (which scored 100%).
   - Results: `sanity.txt`, `sanity_curves.png`.
3. **Baselines** on the test throws (seeds 10000–14999): `random`, `oracle`, `classical_single`, `classical_multi`, `classical_perfect`.
   - **3b.** exp05's frozen policy (`../exp05_ball_noise/rl_policy.pth`) on the same throws → `rl_nodelay`.
4. **Train:** 16 envs, 25M steps, seed 1 (`outputs/rl_exp06/`).
5. **Validate:**
   - every snapshot on validation throws 0–499 → `validation.md`;
   - `classical_multi` on the same throws, as the reference line.
   - The highest catch rate is picked; a tie goes to the earlier snapshot.
6. **Training curves:** `training_curves.png`.
7. **Freeze** the pick to `rl_policy.pth`, then **test once** on the test throws → `rl.csv`.
8. **Summary** (`summary.md`): catch rates with 95% CIs, the paired McNemar test against `classical_multi`, and catch rate by delay and by noise level.

**Decision rules, fixed now:**
- **RL beats the classical catcher** only if `rl`'s test catch rate is above `classical_multi`'s and the paired test gives p < 0.05. There is no retraining or re-picking after the test result.
- **"Does the delay break RL?"** is answered by `rl`'s test catch rate:
  - against exp05's 99.8%;
  - per delay step, next to `classical_multi`'s drop (`figures/catch_vs_delay.png`).
- **One training seed.** If RL does badly, a second seed is needed before blaming the delay rather than an unlucky run.

## Reading the training curves

The same as exp05 (see `../exp05_ball_noise/README.md`, "Reading the training curves"):
- both low and flat means under-fitting;
- training well above validation means over-fitting;
- a rise and then a fall means unstable training.

## Files

| File | What |
|---|---|
| `STATUS`, `pipeline.log` | pipeline progress |
| `sanity.txt`, `sanity_curves.png` | the sanity gate (stage 2) |
| `validation.md`, `picked.txt` | every checkpoint's validation catch rate, and the pick |
| `training_curves.png`, `training_curves_*.csv` | training curves (stage 6) |
| `rl_policy.pth` | the frozen pick. `*.pth` is git-ignored; commit with `git add -f`. |
| `<controller>.csv` / `.json` | one row per test throw / settings and commit. `rl_nodelay` is exp05's policy. |
| `summary.md` | all tables |
| `figures/` | report figures (`plot_results.py`), including `catch_vs_delay.png` |

## Reproduce

```bash
cd catch_it
systemd-run --user --unit=exp06 -p MemoryMax=11G -p MemorySwapMax=0 --nice=10 \
  --setenv=OMP_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 \
  --working-directory=$PWD systemd-inhibit --what=sleep:idle --why=exp06 bash run_exp06.sh
```

Test only, from the frozen policy:

```bash
python eval_catch.py --exp exp06_ball_noise_delay --controller rl --checkpoint results/exp06_ball_noise_delay/rl_policy.pth
```
