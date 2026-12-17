# HoopCatch: Learning to Catch a Thrown Ball with a Hoop

ECE1508 course project

A fixed-base xArm6 with a hoop (ring + net) on its last link learns, with PPO in MuJoCo, to catch balls thrown at it. Built on the [Catch It](https://github.com/hang0610/Catch_It) codebase (Zhang et al., ICRA 2025, MIT License). The original README is in [catch_it/README.md](catch_it/README.md).

## SAC baseline with action delay

[Replay-Q2 report](catch_it/results/sac_replay_q2/README.md) · [Delay comparison](catch_it/results/sac_replay_q2/sweep/delay_comparison.png) · [Frozen SAC policy](catch_it/results/sac_replay_q2/sac_policy.pth)

SAC caught 3,842 of 5,000 throws (76.84%) with a random delay of 0–4 steps. The report also compares SAC, PPO and the classical catcher on the same 256 throws at each delay from 0 to 7 steps.

## Repository layout

Main directories and files are described below:

| Path | Contents |
|---|---|
| [catch_it/](catch_it/) | Code: environment, PPO trainer, configs, robot model |
| [catch_it/configs/env/DcmmCfg.py](catch_it/configs/env/DcmmCfg.py) | Settings you can tune: throws, reward weights, action scales, noise, randomization |
| [catch_it/gym_dcmm/envs/DcmmVecEnv.py](catch_it/gym_dcmm/envs/DcmmVecEnv.py) | Environment: observation, action → IK, reward, catch detection |
| [catch_it/configs/train/DcmmPPO.yaml](catch_it/configs/train/DcmmPPO.yaml) | PPO hyperparameters |
| [catch_it/RUN_COMMANDS.md](catch_it/RUN_COMMANDS.md) | Full command reference |
| [catch_it/eval_catch.py](catch_it/eval_catch.py) | Evaluates any controller (RL checkpoint, classical catcher, oracle, random) on fixed throw seeds |
| [catch_it/gym_dcmm/classical/](catch_it/gym_dcmm/classical/) | The classical (non-learning) catcher: ballistic fit plus re-planning |
| [demo.sh](demo.sh) | 20-throw demo: RL policy vs classical catcher, prints catch rates |


## Setup

The environment setup instructions are below:

```bash
conda create -n dl-rl python=3.8
conda activate dl-rl
pip install torch torchvision torchaudio
cd catch_it
pip install -e .
pip install -r ../requirements.txt
```

Or in one step: `conda env create -f environment.yaml`. Tested with Python 3.8, MuJoCo 3.2.3, PyTorch 2.4.1.

## Experiment names

The experiments in the paper are named differently from the folders in `catch_it/results/`:

| Paper name | Folder / experiment | Setting |
|---|---|---|
| RL1 | `exp05_ball_noise` (exp05) | Ball sensor noise, no action delay |
| RL2 | `exp06_ball_noise_delay` (exp06) | Ball sensor noise plus action delay |

Each folder holds that policy's weights (`rl_policy.pth`).

## Demo

With the env active, from the repo root:

```bash
./demo.sh
```

It runs the RL2 policy and the classical catcher on the same 20 throws (seeds 10000-10019 and action delay) and prints the catch rate of each. Per-throw results go to `catch_it/results/demo/`. 


Add `--viewer` to an `eval_catch.py` call inside it to watch in MuJoCo.


The action delay is read from [DcmmCfg.py](catch_it/configs/env/DcmmCfg.py), so set `act_delay` to the experiment's value first: `[1]` for no delay (RL1), `[1, 2, 3, 4, 5]` for the 4 levels of delay as used in the paper.

## Acknowledgement

This project builds on [Catch It! Learning to Catch in Flight with Mobile Dexterous Hands](https://github.com/hang0610/Catch_It) by Y. Zhang, T. Liang, Z. Chen, Y. Ze, and H. Xu (ICRA 2025), released under the MIT License ([catch_it/LICENSE](catch_it/LICENSE)).
