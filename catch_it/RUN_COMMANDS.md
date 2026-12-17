# Run Commands (local setup: ThinkPad P14s Gen 5, RTX 500 Ada)

Task: `HoopCatch` — fixed-base xArm6 catches a thrown ball with the hoop.
Design notes (states, actions, rewards, throws, what to tune): `../docs/hoop_rl_design.md`.

Always start from the project folder with the conda env active:

```bash
cd ~/ece1508/catch_it
conda activate dl-rl
```

## 0. Sanity checks

```bash
nvidia-smi                                   # GPU visible?
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
pgrep -af train_DCMM                         # leftover processes? kill with: pkill -f train_DCMM
```

## 1. Check the environment (no learning)

Run from `gym_dcmm/envs/`. The oracle is a privileged scripted controller that drives the hoop to the
throw's aim point; it should catch ~95% of the throws. If it doesn't, the env is broken, not the policy.

```bash
cd gym_dcmm/envs
python DcmmVecEnv.py --oracle --episodes 100            # headless, prints the outcome of every episode
python DcmmVecEnv.py --oracle --viewer                  # watch it (real time)
python DcmmVecEnv.py --viewer                           # drive the hoop with the keyboard
python DcmmVecEnv.py --oracle --episodes 3 --print_reward   # print every reward term each step
cd ../..
```

Keyboard: arrows = hoop x/y, numpad `+`/`-` = z, numpad `7`/`9` = tilt about hoop x, `4`/`6` = tilt about hoop y.

## 2. Train

Smoke test (~1 min, checks everything works):

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
systemd-run --user --scope -p MemoryMax=12G \
nice -n 10 python train_DCMM.py task=HoopCatch num_envs=8 device_id=0 \
  train.ppo.max_agent_steps=30000 output_name=smoke_test
```

Full run (auto-stops after 10 h; remove `timeout --signal=INT 10h` to run the full 25M steps):

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
systemd-run --user --scope -p MemoryMax=12G \
nice -n 10 timeout --signal=INT 10h \
python train_DCMM.py task=HoopCatch num_envs=8 device_id=0 output_name=hoop_full \
  2>&1 | tee hoop_full.log
```

- Stop any time with **Ctrl+C** — checkpoints are saved every epoch.
- Time estimate: `max_agent_steps / FPS` seconds (≈500 FPS with 8 envs here → 25M steps ≈ 14 h).
- No camera rendering happens during training, so `MUJOCO_GL=egl` is not needed anymore.

## 3. Monitor training

```bash
tensorboard --logdir ~/ece1508/catch_it/outputs
```

Open http://localhost:6006 and watch:

- `metrics/episode_success_per_step` — catch rate (the number that matters)
- `metrics/episode_rewards_per_step` — total reward per episode
- `episode/min_path_dist` — closest the hoop got to the ball's predicted path (should shrink towards 0)
- `episode/outcome/*` — fraction of episodes ending in catch / ball_floor / ball_robot / collision / timeout
- `episode/rim_hits`, `episode/ik_fails` — per-episode counts

## 4. Find the trained policy

```bash
ls outputs/hoop_full/*/*/nn/
```

- `best_reward_XX.XX.pth` — best checkpoint (use this)
- `last.pth` — most recent epoch

## 5. Test a policy

Full post-training walkthrough (reading the results, comparing checkpoints, diagnosing failures): `../docs/after_training.md`.

> Test mode stops by itself after `train.ppo.max_test_steps` (10000) agent steps; Ctrl+C also works.
> Paths containing `:` must be wrapped as `'checkpoint="..."'`.

Watch in the 3D viewer:

```bash
python train_DCMM.py task=HoopCatch test=True num_envs=1 device_id=0 viewer=True \
  'checkpoint="/home/zweminhtetaung/ece1508/catch_it/outputs/hoop_full/<date>/<time>/nn/best_reward_XX.XX.pth"'
```

Measure the catch rate (no window, 8 parallel sims; read `mean_success` once `Sample Length` hits 100):

```bash
python train_DCMM.py task=HoopCatch test=True num_envs=8 device_id=0 \
  'checkpoint="/home/zweminhtetaung/ece1508/catch_it/outputs/hoop_full/<date>/<time>/nn/best_reward_XX.XX.pth"'
```

## 6. Resume an interrupted run

Only weights + obs normalizer are restored; step counter, optimizer, and best-reward reset. Set the remaining budget yourself.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
systemd-run --user --scope -p MemoryMax=12G \
nice -n 10 python train_DCMM.py task=HoopCatch num_envs=8 device_id=0 output_name=hoop_full_resume \
  'checkpoint="/path/to/nn/last.pth"' \
  train.ppo.max_agent_steps=<remaining_steps>
```

## exp05: ball noise, steadier PPO settings (whole pipeline, ~14 h)

What and why: `results/exp05_ball_noise/README.md`. One background job runs everything: smoke test, settings check,
baselines, training, checkpoint choice on the validation throws, training curves, test, summary.
It survives closing the terminal, is memory-capped (11G), and keeps the laptop from sleeping (keep it plugged in).

```bash
systemd-run --user --unit=exp05 -p MemoryMax=11G -p MemorySwapMax=0 --nice=10 \
  --setenv=OMP_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 \
  --working-directory=$PWD systemd-inhibit --what=sleep:idle --why=exp05 bash run_exp05.sh

cat results/exp05_ball_noise/STATUS                        # running <stage> / done / failed <stage>
tail -f results/exp05_ball_noise/pipeline.log
grep "Agent Steps" outputs/rl_exp05/train.log | tail -n 3  # training progress (catch rate, LR, exploration std)
systemctl --user stop exp05                                 # stop; rerunning skips the stages already done
```

Results: `results/exp05_ball_noise/` (`summary.md`, `validation.md`, `training_curves.png`, `sanity.txt`).
Training curves of any run: `python plot_training.py --run_dir outputs/<name>/<date>/<time> --out <file>`.

## Gotchas

- `horizon_length * num_envs` (512 * num_envs) must be divisible by `train.ppo.minibatch_size` (2048) → use `num_envs` = 4, 8, 12, 16…
- Too many envs freezes the laptop (RAM/CPU). 8 is safe here; try 16 only after a short FPS test.
- No GPU / driver issue → use `device_id=-1` (CPU; training speed barely changes since simulation is CPU-bound).
- Checkpoints from the old Tracking/Catching tasks do not load (different observation/action sizes).
- Output folder timestamps use Asia/Shanghai time, not local time.

## SAC baseline with exp06 action delay

From `catch_it/` in the same Python environment as PPO, use PowerShell:

```powershell
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = "1"
$env:PYTHONUTF8 = "1"
python train_DCMM.py train=DcmmSAC num_envs=16 seed=1 device_id=0 output_name=sac_exp06
python compare_sac.py --workers 4
```

The training command uses the existing ball noise and random 0–4 step delay (40 ms per step).
The policy sees the same 35 inputs and commands the same five actions as PPO. Both use
256/128 ELU layers, running input normalization, reward scale 0.1, gamma 0.99, fixed
learning rate 0.0003, and a 25M environment-step budget. Each full collection has
512 steps per environment. SAC starts with 8,192 random transitions and draws 20 batches
of 2,048 from a 1M replay buffer per full collection. This matches PPO's nominal five
passes in sample count. PPO can stop early on KL. SAC uses twin Q functions, Polyak
targets and learned entropy temperature. The compute cost per update differs.

The trainer prints the run's `nn` directory. The latest actor is `last.pth`. Every 125
collections (1,024,000 steps) it saves an actor snapshot and replaces `resume.pth`
with the learning state including replay. To resume, append
`checkpoint=outputs/sac_exp06/<date>/<time>/nn/resume.pth` to the training command.
Simulation episodes restart and the new run has its own directory. When validating a
resumed run, include earlier snapshots from the original run in the new nn directory.

The comparison defaults to the newest run under `outputs/sac_exp06`. Use
`--nn_dir outputs/sac_exp06/<date>/<time>/nn` to select one explicitly.
It selects SAC by catch rate on seeds 0–499, breaking ties in favor of the earlier
snapshot, then evaluates that policy and the frozen exp06 PPO on seeds 10000–14999
on this machine. See `comparison/summary.md` next to `nn/` for paired statistics and
catch rates by action delay. Use `--quick` for a pipeline check on seeds 0–7 only.

### Second SAC run with more frequent replay updates

Keep the first process running. In another terminal with the same environment and
thread limits, from `catch_it/` start a fresh training run:

```powershell
python train_DCMM.py --config-name sac_replay
```

The preset inherits the exp06 SAC configuration. It uses two environment workers
for lower memory use alongside the original job. After 8,192 warmup transitions,
each 256 new transitions trigger 16 optimizer updates with batches of 256.
The first 8,192-step report covers the end of warmup (16 updates). Each following
full report covers 512 updates, versus 20 for the original. This samples 16 replay
rows per environment step versus 5. The temperature optimizer uses 1.2e-5 to keep
its learning rate per environment step close to the original. This comparison
changes several hyperparameters together, so it cannot isolate the effect of one.

Use the printed `nn` directory under `outputs/sac_exp06_replay`. The snapshots are
spaced 1,024,000 steps apart. Match runs by step, not epoch number. For example,
the first snapshot is `ep_4000_step_0001m_actor.pth`. To validate it before training
finishes, replace the date/time placeholders with the printed run directory:

```powershell
python eval_catch.py --controller rl --checkpoint outputs/sac_exp06_replay/<date>/<time>/nn/ep_4000_step_0001m_actor.pth --seeds 0:500 --workers 1 --exp replay_1m --out_dir outputs/validation
```

For final evaluation use `python compare_sac.py --nn_dir outputs/sac_exp06_replay/<date>/<time>/nn`.
### Fine-tune a validated SAC checkpoint

From `catch_it/`, keep the same Python environment and thread limits. Supply a
checkpoint explicitly. Use the actor that scored highest on validation seeds
0–499 or the matching full archive if available.

```powershell
python train_DCMM.py --config-name sac_finetune checkpoint=outputs/sac_exp06_replay/<date>/<time>/nn/ep_16000_step_0004m_actor.pth
```

The new run writes to `outputs/sac_exp06_finetune`. The 25M budget includes the
source checkpoint's steps. Actor and critic use 1e-4. The alpha optimizer uses
1.2e-5. Both modes start fresh simulation episodes.

- **Actor file** — restore the actor and observation statistics. The initial
  temperature of 0.00492 approximates the 4.096M log. All optimizers, critics
  and replay start fresh. Use the saved stochastic policy to collect data and
  hold the actor, temperature and observation statistics fixed for 65,536 steps.
  Train critics once 8,192 samples are available. The initial actor is kept as
  a candidate for validation. For another source, adjust `train.sac.initial_alpha`
  using its log. This is a separate experiment with a critic restart.
- **Full resume file** — restore replay, critics, target networks, alpha, optimizer
  moments and training counters. Fine-tune mode applies the configured learning
  rates after loading optimizer state. A completed critic warmup is not repeated.

Every 1,024,000 cumulative steps the fine-tuning preset archives a complete
`resume_step_<steps>.pth` alongside the evaluation policy and rolling `resume.pth`.
Allow about 310 MB per archive. Set `train.sac.archive_resume=false` to keep
only the rolling full state. For comparisons, use the same validation seeds and
cumulative steps and keep the test throws separate.

### Conservative SAC continuation with validation selection

From `catch_it/`, start in a new output directory. Use a complete training
checkpoint and, optionally, an earlier SAC actor to protect during model selection.
For the first comparison, stop at 6,144,000 cumulative steps, the next Replay-8
snapshot after 5,120,000. Replace the example date/time with the source run.

```powershell
$source = "outputs/sac_exp06_replay/<date>/<time>/nn"
python train_DCMM.py --config-name sac_stable "checkpoint=$source/resume_step_5120000.pth" "train.sac.incumbent=$source/ep_16000_step_0004m_actor.pth" train.sac.max_agent_steps=6144000
```

- The actor, critics, target, replay, normalization, Adam moments and temperature
  come from the full checkpoint. Simulator episodes restart. The reference actor
  is only used for validation. To continue a stable run, use its full
  `resume.pth` and pass its `best_validation.pth` as the incumbent.
- Each collection contains 2 × 4096 transitions, the same sample count as
  exp06 PPO's 16 × 512. The critic uses 256 batches of 256 rows at 3e-4.
  The actor uses 3e-5. After each actor step, measure mean KL(old || new)
  on a fixed subset of that collection, using the same normalization.
  Reaching 0.02 pauses actor and temperature updates for the rest of the
  collection. The triggering step is retained, so the reported KL may exceed
  0.02. The next collection has a new reference policy.
- The default run ends at 25M cumulative steps. A separate evaluator runs
  on the optional incumbent, the starting actor, every 1,024,000 steps on
  the collection grid, and the final actor. Allow about 310 MB per archived
  full checkpoint. Check `validation/rl_*.csv` and `validation/rl_*.json`
  for fixed seeds 0–499. Training pauses during validation.
- `nn/best_validation.pth` stores an inference policy and normalization.
  Only strictly more catches replace it. The live training policy in
  `nn/last.pth` may regress. This selection rule provides no guarantee on
  unseen throws. Reserve seeds 10000–14999 for final comparison and report
  the selected policy's original step and source if the incumbent wins.
  The earlier reference and starting actor are also saved as immutable
  `ep_*.pth` files for the existing `compare_sac.py` pipeline.

### Native SAC with two critic updates per policy update

Run the PyTorch SAC trainer from `catch_it/` in the project environment.

```powershell
python -u train_DCMM.py --config-name sac_replay_q2
```

This is a fresh run with seed 1. No policy or replay data is loaded by
default. Keep the exp06 reward, action delay, ball noise, 35-value observation,
network, running normalization, twin critics and circular replay. The preset
inherits from `sac_replay` and keeps a 256-transition block using eight
environments × 32 steps. The replay buffer holds one million transitions.
The first update block follows 8,192 random transitions.

Each block trains the critics on 32 minibatches of 256 and the policy and
temperature on 16. Every second critic step triggers a policy update. The
schedule continues across block boundaries and resumes. Actor and critic
learning rates remain 3e-4. The temperature starts at 0.1, with its learning
rate increased from 1.2e-5 to 4.8e-5 to test earlier exploration decay.
The policy retains its gradient norm limit of 1. The Q limit of 16 is above
the 95th percentiles of 13.1–15.0 measured on three native replay checkpoints.
These are experimental settings. The combined run cannot attribute outcomes
to a single parameter change.

Each normal 8,192-step report covers 1,024 critic and 512 policy updates.
The first report covers the warmup boundary with 32 and 16 respectively.
Check TensorBoard `sac/critic_grad_norm` (before clipping),
`sac/critic_clip_fraction`, `sac/actor_updates`, `sac/entropy` and `sac/alpha`.

The default budget is 1,024,000 steps. Under `outputs/sac_exp06_replay_q2`
the trainer archives a full resume state every 204,800 steps and validates
the actor on throws 0–499. Use `validation/rl_step_1024000.json` for an
equal-step comparison with the original Replay run. `nn/best_validation.pth`
keeps the highest validation catch count within this run, including the
normalization statistics. The training policy can still regress.
