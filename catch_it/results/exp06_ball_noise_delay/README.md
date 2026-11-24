# exp06: exp05 plus action delay

Author: Zwe Min Htet Aung

**Status:** written 2026-11-23, before the run. Every section below was written, and the protocol fixed, before any exp06 result was seen.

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
