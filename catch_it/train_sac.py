"""
Author: Zwe Min Htet Aung
ABOUT: exp08 — train SAC (stable-baselines3) on HoopCatch in place of Pengze's PPO (train_DCMM.py), to test
whether exp06's result (RL beats classical_multi under action delay) is specific to PPO. Everything but the
learning algorithm is kept as in exp06: the env and its rewards, throws and noise, the 35-number observation,
the 5 actions, 16 parallel envs seeded 1..16, gamma 0.99, input normalization by running mean/std, reward x 0.1,
and a 256-128 ELU network. SAC settings are the stable-baselines3 defaults except where noted in SAC_KW.
Snapshots (about every 1M steps, plus last) go to <run>/nn/ as ep_<k>_step_<MMMM>m_sac.zip with the input
normalization in a .norm.npz next to each, so validate_checkpoints.py and eval_catch.py --controller sac use them.

Usage (from catch_it/, env active):
  python train_sac.py --act_delay 1,2,3,4,5 --steps 10000000 --output_name sac_exp08
  python train_sac.py --act_delay 1,2,3,4,5 --steps 30000 --output_name sac_smoke          # smoke test
  python train_sac.py --act_delay 1,2,3,4,5 --steps 2000000 --aim_obs --output_name sac_sanity   # sanity check
Output: outputs/<output_name>/<date>/<time>/ with nn/, progress.csv (training curves), config.json, git.txt
"""
import os, sys
CATCH_IT = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [CATCH_IT, os.path.join(CATCH_IT, "gym_dcmm")]
os.chdir(CATCH_IT)
import argparse
import collections
import datetime
import json
import subprocess
import time
import numpy as np

from gym_dcmm.algs.sac_hoop import make_hoop_env, parse_delay, set_act_delay, norm_path

OUTCOME_NAMES = ["none", "catch", "ball_floor", "ball_robot", "collision", "timeout"]


def git_info():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=CATCH_IT, text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD"], cwd=CATCH_IT) != 0
        return commit, dirty
    except Exception:
        return "unknown", True


def main():
    p = argparse.ArgumentParser(description="Train SAC on HoopCatch (exp08)")
    p.add_argument("--act_delay", required=True, help="DcmmCfg.act_delay['arm'] values, e.g. 1,2,3,4,5 (0-4 steps) or 1")
    p.add_argument("--steps", type=int, default=10_000_000, help="env steps (all envs together)")
    p.add_argument("--num_envs", type=int, default=16)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--gradient_steps", type=int, default=4, help="gradient steps per vector step (16 transitions)")
    p.add_argument("--save_every", type=int, default=1_000_000, help="env steps between snapshots")
    p.add_argument("--aim_obs", action="store_true", help="sanity check: the aim point replaces object.rel_pos3d")
    p.add_argument("--output_name", required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    delay = parse_delay(args.act_delay)
    set_act_delay(delay)

    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

    SAC_KW = dict(
        learning_rate=3e-4,           # SB3 default (and PPO's)
        buffer_size=1_000_000,        # SB3 default
        batch_size=256,               # SB3 default
        tau=0.005,                    # SB3 default
        gamma=0.99,                   # as PPO
        learning_starts=20_000,       # random actions first (SB3 default 100, too few for 16 envs)
        train_freq=1,                 # every vector step (16 transitions) ...
        gradient_steps=args.gradient_steps,   # ... this many updates (1 update per 4 transitions at 4)
        ent_coef="auto", target_entropy="auto",   # SB3 default: entropy weight tuned to -5 (= -actions)
        policy_kwargs=dict(net_arch=[256, 128], activation_fn=torch.nn.ELU),   # PPO's network size/activation
    )

    stamp = datetime.datetime.now().strftime("%Y-%m-%d/%H-%M-%S")
    run_dir = os.path.join(CATCH_IT, "outputs", args.output_name, stamp)
    nn_dir = os.path.join(run_dir, "nn")
    os.makedirs(nn_dir, exist_ok=True)
    commit, dirty = git_info()
    if dirty:
        print("WARNING: uncommitted changes; git.txt cannot pin the code of this run", flush=True)
    with open(os.path.join(run_dir, "git.txt"), "w") as f:
        f.write("commit {}\ndirty {}\n".format(commit, dirty))
    cfg = dict(vars(args), act_delay_values=delay, algo="SAC (stable-baselines3)",
               sac={k: (str(v) if k == "policy_kwargs" else v) for k, v in SAC_KW.items()}, reward_scale=0.1,
               obs_norm="VecNormalize(norm_obs=True, norm_reward=False, clip_obs=10)")
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    print("run dir:", run_dir, flush=True)

    venv = make_vec_env(make_hoop_env, n_envs=args.num_envs, seed=args.seed, vec_env_cls=SubprocVecEnv,
                        vec_env_kwargs={"start_method": "spawn"},
                        env_kwargs={"act_delay": delay, "aim_obs": args.aim_obs, "reward_scale": 0.1})
    venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0, gamma=0.99)

    model = SAC("MlpPolicy", venv, seed=args.seed, device=args.device, verbose=0, **SAC_KW)
    model.set_logger(configure(run_dir, ["csv"]))

    class Track(BaseCallback):
        """Episode outcomes, a progress line every ~100k steps, the training-curve row, and the snapshots."""

        def __init__(self):
            super().__init__()
            self.last = collections.deque(maxlen=400)      # outcomes of the last 400 episodes (~ PPO's meter)
            self.rew = collections.deque(maxlen=400)
            self.ep_ret = np.zeros(args.num_envs)
            self.next_print, self.next_save, self.k = 100_000, args.save_every, 0
            self.t0 = time.time()

        def save(self, name):
            path = os.path.join(nn_dir, name + ".zip")
            self.model.save(path, exclude=["replay_buffer"])
            rms = venv.obs_rms
            np.savez(norm_path(path), mean=rms.mean, var=rms.var, count=rms.count,
                     epsilon=venv.epsilon, clip_obs=venv.clip_obs)

        def _on_step(self):
            infos, dones, rews = self.locals["infos"], self.locals["dones"], self.locals["rewards"]
            self.ep_ret += rews
            for i in np.nonzero(dones)[0]:
                self.last.append(int(infos[i]["outcome"]))
                self.rew.append(self.ep_ret[i] / 0.1)          # in the env's own reward units, as PPO reports
                self.ep_ret[i] = 0.0
            n = self.num_timesteps
            if self.last:
                oc = np.array(self.last)
                self.logger.record("rollout/train_catch", float(np.mean(oc == 1)))
                self.logger.record("rollout/episode_reward", float(np.mean(self.rew)))
                for j, name in enumerate(OUTCOME_NAMES[1:], start=1):
                    self.logger.record("outcome/" + name, float(np.mean(oc == j)))
            if n >= self.next_print:
                self.next_print += 100_000
                self.logger.record("time/total_timesteps", n)
                self.logger.record("time/fps", n / (time.time() - self.t0))
                print("Agent Steps: {}K | FPS: {:.1f} | Time: {:.1f} min | Catch: {:.3f} | Reward: {:.2f} | ent_coef: {}".format(
                    n // 1000, n / (time.time() - self.t0), (time.time() - self.t0) / 60,
                    np.mean(np.array(self.last) == 1) if self.last else float("nan"),
                    np.mean(self.rew) if self.rew else float("nan"),
                    self.logger.name_to_value.get("train/ent_coef", "-")), flush=True)
                self.logger.dump(n)
            if n >= self.next_save:
                self.next_save += args.save_every
                self.k += 1
                self.save("ep_{}_step_{:04d}m_sac".format(self.k, int(round(n / 1e6))))
            return True

    track = Track()
    model.learn(total_timesteps=args.steps, callback=track, log_interval=None, progress_bar=False)
    track.save("last")
    venv.close()
    print("done: {} steps in {:.1f} min, snapshots in {}".format(model.num_timesteps, (time.time() - track.t0) / 60,
                                                                 nn_dir), flush=True)


if __name__ == "__main__":
    main()
