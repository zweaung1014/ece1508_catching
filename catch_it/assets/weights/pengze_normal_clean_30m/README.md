# Clean PPO Catching Checkpoints

This package contains the original `nn` directory from the clean PPO run
`outputs/pengze_normal_clean_v3_30m/2026-11-13/07-35-09`.
Use it with the `pengze-catch` branch at source commit
`70a15893706def90e5e4ea5050313365c441fc63`.

## Files

- `nn/last.pth`: latest model at 30,000,128 cumulative environment steps.
- `nn/best_reward_108.99.pth`: model selected by best smoothed training return,
  not by a separate evaluation success rate.
- `nn/ep_*.pth`: periodic checkpoints retained from the original directory.
- `manifest.json`: file sizes, SHA-256 hashes, and the latest saved step count.

Full checkpoints contain policy and value parameters, normalizers, and training
restoration state. They are not just standalone actor weights.

## Environment and Results

The policy uses one 35-feature observation frame and five actions: three
Cartesian target increments and two local tilt increments. Control runs at
25 Hz. Position and tilt scales are 0.04 m and 0.1 rad per component per step.
The 0.15 m target lead limit, workspace, IK, and PID are retained.

The clean configuration has zero added arm, hoop, and ball observation noise;
zero multiplicative actuator noise; zero ball damping; and no extra action
delay. Gravity is fixed at -9.81 m/s^2. Throws, ball size and mass, and existing
controller randomization remain randomized. Success uses the geometric
ring-crossing criterion rather than sustained net retention.

Final-1M mean online smoothed training success is approximately 96.90%.
No separate evaluation of this final 30M checkpoint is included here.
The archived 97.5% evaluation belongs to the earlier 25M checkpoint and
must not be attributed to these weights without evaluating them.

## Evaluate

Run from `catch_it` using the project's Python environment and clean settings:

```powershell
python train_DCMM.py test=True seed=20261129 num_envs=1 device_id=0 viewer=False output_name=clean_30m_eval checkpoint=assets/weights/pengze_normal_clean_30m/nn/last.pth train.ppo.test_num_episodes=10000 train.ppo.max_test_steps=20000
```

Set `viewer=True` to inspect the scene; use `device_id=-1` for CPU execution.
Tests stop by step budget. `test_num_episodes` is a statistics window capacity,
not an exact episode stopping condition.

## Resume

```powershell
python train_DCMM.py seed=42 num_envs=8 device_id=0 output_name=clean_40m_resume checkpoint=assets/weights/pengze_normal_clean_30m/nn/last.pth train.ppo.bounds_loss_coef=0.001 train.ppo.max_agent_steps=40000000
```

The step target is cumulative. Simulator episodes restart after restoration.

## Publishing

Checkpoint extensions are ignored by the repository. Force-add only the
intended `nn` directory if these files are to be committed. Stage this README
and `manifest.json` normally. Do not force-add the full outputs directory.
