# HoopCatch with delayed actions · SAC Replay-Q2

**Pengze** · ECE1508 · 17 December 2026 · Completed

**SAC caught 3,842 of 5,000 throws (76.84%) in the exp06 test.** It finished 8.74 percentage points ahead of PPO trained without delay (RL1), 8.42 points behind the classical catcher and 17.14 points behind PPO trained with delay (RL2). Most of the gap to RL2 opened at longer delays.

## Why

How well does a Soft Actor-Critic policy handle an unknown action delay on the same noisy catching task as [exp06](../exp06_ball_noise_delay/README.md)? We also tested how the frozen policy handled delays beyond the training range. This report summarizes completed runs. All follow-up comparisons are exploratory.

## Results

### Standard test with a random delay of 0–4 steps

Every controller faced the same 5,000 throw seeds (10000–14999), with one delay per throw. We ran the selected SAC policy and paired each outcome with the [project baseline records](../project_results/). We checked the seed, delay, throw, sensor noise and PID settings before comparing outcomes.

| Controller | Training delay | Caught | Catch rate | 95% Wilson interval |
|---|---|---:|---:|---:|
| PPO (RL2) | 0–4 | 4,699 | 93.98% | 93.3%–94.6% |
| Classical (`classical_multi`) | No training | 4,263 | 85.26% | 84.3%–86.2% |
| **SAC Replay-Q2** | **0–4** | **3,842** | **76.84%** | **75.7%–78.0%** |
| PPO (RL1) | 0 | 3,405 | 68.10% | 66.8%–69.4% |

- **Paired results.** SAC alone caught 318 throws that the classical catcher missed. The classical catcher alone caught 739. The exact two-sided McNemar test gives p = 3.39 × 10⁻³⁹. Against RL2, the corresponding counts were 66 and 923. [All paired tests and per-delay counts](summary.md).
- **Where the gap opens.** At zero delay, SAC trailed RL2 by 4.59 percentage points (94.19% vs 98.78%). At four steps, the gap reached 32.32 points (51.61% vs 83.93%).
- **Misses.** Of SAC's 1,158 misses, the ball hit the floor 915 times and the robot 242 times. One throw timed out.

### Fixed delays from 0 to 7 steps

![Catch rate by action delay for SAC, PPO and the classical controller](sweep/delay_comparison.png)

Each point averages **256 throw seeds** (30000–30255). We replayed each seed at all eight delays for all three controllers, for 6,144 episodes. One control step lasts 40 ms. Bands show pointwise 95% Wilson intervals. The grey area marks delays beyond the training range for SAC and RL2.

| Controller | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SAC Replay-Q2** | **92.6%** | **88.7%** | **82.0%** | **66.8%** | **50.0%** | **34.0%** | **30.5%** | **25.8%** |
| PPO (RL2) | 98.4% | 98.4% | 95.3% | 92.6% | 85.9% | 71.5% | 61.3% | 49.2% |
| Classical | 99.6% | 97.7% | 87.9% | 77.3% | 69.1% | 56.2% | 40.6% | 27.3% |

SAC caught 237 of 256 balls with no delay, 128 at 160 ms and 66 at 280 ms. Its equal-weight mean was **76.02% at delays 0–4** and **30.08% at delays 5–7**. The standard test above uses different throws and samples one delay per throw, which explains why the two in-range estimates differ.

[Comparison PDF](sweep/delay_comparison.pdf) · [SAC-only figure](sweep/sac_delay.png) · [SAC-only PDF](sweep/sac_delay.pdf) · [Per-delay statistics](sweep/summary.csv)

### Training and checkpoint selection

![SAC training and validation catch rates over 3.072 million steps](training_curves.png)

Validation peaked at **397/500 (79.4%) after 1,843,200 environment steps**. The main run finished at 337/500 (67.4%) after 3,072,000 steps. Mean validation return also fell, from 81.50 to 67.13. These measurements show a loss of catching performance. They do not establish the cause or isolate a reward-design problem.

We restarted four runs from the full training state at the peak. After another 614,400 steps the unchanged restart reached 62.6%, halving the actor learning rate reached 59.2%, halving the critic learning rate reached 60.4%, and updating the actor and temperature every fourth critic update (Q4) reached 52.4%. None of the tested follow-up checkpoints improved on the selected actor. [Validation results at each step](validation.md).

## Setting shared with RL2

- **Environment.** A fixed-base arm moves a hoop to intercept the ball. At each reset the simulator draws an action delay of 0–4 steps, ball position noise of 5–20 mm and velocity noise of 0.1–0.4 m/s (standard deviations), and PID gain multipliers of 0.75–1.25. Wind and drag are off.
- **Input and action.** The policy sees one normalized 35-value observation, including the previous action. It does not receive the delay. Five bounded commands move and tilt the hoop. Evaluation uses the deterministic action, the hyperbolic tangent of the actor mean.
- **Reward.** The [exp06 weights](../../configs/env/DcmmCfg.py) give +100 for a catch and −10 for floor contact, robot contact or collision. Path proximity, progress, alignment, rim contact, action changes and failed inverse kinematics also contribute. Training scales the reward by 0.1. The return tables use unscaled episode sums.

## What differs

We trained [our PyTorch SAC implementation](../../gym_dcmm/algs/sac_hoop.py) from scratch with training seed 1. The actor learns a squashed Gaussian policy. Two critics estimate action values, and the smaller target estimate enters the bootstrap. The entropy weight adapts during training.

| Setting | Replay-Q2 |
|---|---|
| Hidden layers | 256 and 128 units, ELU |
| Collection | 8 environments × 32 steps = 256 transitions |
| Replay | 1,000,000 transitions, 8,192 random steps at startup |
| Updates per collection after warmup | 32 twin-critic updates, 16 actor and temperature updates, batch size 256 |
| Learning rates | Actor and critics 0.0003, temperature 0.000048 |
| Discount and target smoothing | γ = 0.99, τ = 0.005 |
| Gradient norm limits | Actor 1, critics 16 |
| Initial temperature and target entropy | 0.1 and −5 |

## Protocol and limitations

1. We trained Q2 in three stages ending at 1.024M, 2.048M and 3.072M steps. The last two stages resumed the previous stage's full state. Simulator episodes restarted at each boundary.
2. Every 204,800 steps, we evaluated the deterministic actor on validation seeds 0–499 with random delays of 0–4. The highest catch count won, with ties going to the earlier checkpoint. We used that actor and its matching observation statistics in both test protocols.
3. The reported results describe one training seed. The intervals measure variation across throws. In the fixed-delay sweep, observations across delay levels are paired. The 256 seeds are evaluation seeds.
4. The selected SAC and RL2 actors had seen 1,843,200 and 19,464,192 environment steps, respectively. Their final test gap compares the available policies. Different training budgets and tuning histories prevent attributing the entire gap to the algorithm.

## Where to find everything

| File | Contents |
|---|---|
| [sac_policy.pth](sac_policy.pth) · [picked.txt](picked.txt) | Frozen actor, observation statistics, selected step and validation count. The text file records provenance and SHA-256. |
| [rl_sac.csv](rl_sac.csv) · [rl_sac.json](rl_sac.json) | Standard test episodes and settings. The paired baselines are [RL2](../project_results/rl2_delay.csv), [Classical](../project_results/classical_multi_delay.csv) and [RL1](../project_results/rl1_delay.csv). |
| [sweep/episodes.csv](sweep/episodes.csv) · [sweep/run.json](sweep/run.json) | Fixed-delay episodes, seeds, model hashes and environment configuration. |
| [runs.json](runs.json) · [validation.csv](validation.csv) | Seven training configurations and 13,500 checkpoint validation episodes. Run paths and development commits identify the original local runs. |
| [Training CSV](training_curves_train.csv) · [Validation CSV](training_curves_val.csv) | Training metrics from TensorBoard and aggregate validation scores. |
| [Training preset](../../configs/sac_replay_q2.yaml) · [Selection code](../../gym_dcmm/algs/sac_validation.py) | Training parameters and validation rule. |

## Reproduce

Run from `catch_it/` in the project environment. We used Python 3.10.18, PyTorch 2.7.0, MuJoCo 3.17.0, Gymnasium 0.29.1 and NumPy 1.23.0. Small numerical differences across platforms may affect marginal throws.

**Evaluate the frozen policy.** Both commands write fresh outputs under `outputs/`. The second command also evaluates the existing RL2 and classical baselines.

```bash
python eval_catch.py --controller rl --tag sac --exp q2_test --out_dir outputs --checkpoint results/sac_replay_q2/sac_policy.pth --seeds 10000:15000 --workers 4
python eval_sac_delay.py --sac results/sac_replay_q2/sac_policy.pth --seeds 30000:30256 --workers 4
```

**Rebuild the figures and tables from archived episodes.** These commands do not require retraining.

```bash
python plot_sac_delay.py results/sac_replay_q2/sweep
python tools/sac_replay_report.py
```

**Train from scratch.** The first command runs stage 1. Substitute the new run directory for `<date>/<time>` in each continuation. Full replay, critics and optimizer states remain in local training outputs. The published actor supports inference only.

```bash
python train_DCMM.py --config-name sac_replay_q2
python train_DCMM.py --config-name sac_replay_q2 output_name=sac_exp06_replay_q2_continue train.sac.max_agent_steps=2048000 checkpoint=outputs/sac_exp06_replay_q2/<date>/<time>/nn/resume_step_1024000.pth +train.sac.incumbent=outputs/sac_exp06_replay_q2/<date>/<time>/nn/best_validation.pth
python train_DCMM.py --config-name sac_replay_q2 output_name=sac_exp06_replay_q2_3m train.sac.max_agent_steps=3072000 checkpoint=outputs/sac_exp06_replay_q2_continue/<date>/<time>/nn/resume_step_2048000.pth +train.sac.incumbent=outputs/sac_exp06_replay_q2_continue/<date>/<time>/nn/best_validation.pth
```
