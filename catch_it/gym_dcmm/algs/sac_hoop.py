"""
Author: Zwe Min Htet Aung
ABOUT: exp08 helpers for SAC (stable-baselines3) on HoopCatch: the one-frame observation (the same 35 numbers,
in the same order, as Pengze's PPO trainer's obs2tensor), the env factory used for training, the action-delay
override, and loading a saved SAC snapshot for evaluation.
Kept free of torch / stable-baselines3 imports at module level, so the 16 env worker processes stay small.
"""
import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces

# Same order as PPO_Hoop.obs2tensor and eval_catch.RLController.FRAME_KEYS (35 numbers)
FRAME_KEYS = [("hoop", "pos3d"), ("hoop", "axis3d"), ("hoop", "v_lin_3d"),
              ("arm", "joint_pos"), ("arm", "joint_vel"),
              ("object", "pos3d"), ("object", "v_lin_3d"), ("object", "rel_pos3d"), ("prev_action",)]
OBS_DIM = 35


def flatten_obs(obs):
    return np.concatenate([obs[k[0]] if len(k) == 1 else obs[k[0]][k[1]] for k in FRAME_KEYS]).astype(np.float32)


def parse_delay(text):
    """'1,2,3,4,5' -> [1, 2, 3, 4, 5]: DcmmCfg.act_delay['arm'] values (n = n - 1 steps of delay)."""
    vals = [int(v) for v in str(text).split(",") if v.strip()]
    if not vals or min(vals) < 1:
        raise ValueError("act_delay values are buffer lengths >= 1 (1 = no delay), got " + repr(text))
    return vals


def set_act_delay(vals):
    """Set the per-throw action delay draw in this process (DcmmCfg is read at every reset)."""
    import configs.env.DcmmCfg as DcmmCfg
    if vals:
        DcmmCfg.act_delay = {"arm": list(vals)}
    return DcmmCfg.act_delay


class FlatObs(gym.ObservationWrapper):
    """Dict observation -> the 35-number frame. aim_obs: object.rel_pos3d replaced by the throw's aim point
    (the sanity check of tools/sanity_aim_obs.py)."""

    def __init__(self, env, aim_obs=False):
        super().__init__(env)
        self.aim_obs = aim_obs
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)

    def observation(self, obs):
        if self.aim_obs:
            obs = dict(obs)
            obj = dict(obs["object"])
            obj["rel_pos3d"] = self.env.unwrapped.throw_target.astype(np.float32).copy()
            obs["object"] = obj
        return flatten_obs(obs)


class ScaleReward(gym.RewardWrapper):
    """Reward x scale (PPO trains on reward x 0.1, its reward_scale_value); the success info is unchanged."""

    def __init__(self, env, scale):
        super().__init__(env)
        self.scale = scale

    def reward(self, r):
        return r * self.scale


def make_hoop_env(act_delay=None, aim_obs=False, reward_scale=0.1):
    """One HoopCatch env, built exactly as train_DCMM.py builds each of PPO's envs; called inside the worker."""
    import contextlib, io
    set_act_delay(act_delay)
    with contextlib.redirect_stdout(io.StringIO()):   # the env prints on construction
        from gym_dcmm.envs.DcmmVecEnv import DcmmVecEnv
        env = DcmmVecEnv(task="HoopCatch", camera_name=["top"], render_per_step=False, render_mode="rgb_array",
                         object_name="object", imshow_cam=False, viewer=False,
                         print_obs=False, print_info=False, print_reward=False, print_ctrl=False,
                         print_contacts=False, env_time=2.5, steps_per_policy=20)
    return ScaleReward(FlatObs(env, aim_obs=aim_obs), reward_scale)


def norm_path(model_zip):
    """The observation-normalization file saved next to a snapshot: <name>.zip -> <name>.norm.npz"""
    return os.path.splitext(model_zip)[0] + ".norm.npz"


class SACPolicy:
    """
    A saved SAC snapshot for evaluation: the 35-number frame, normalized with the snapshot's running mean/var
    (as VecNormalize did in training: clip((x - mean) / sqrt(var + eps), -clip, clip)), through the actor's
    deterministic action, tanh(mean) (in [-1, 1]).
    """

    def __init__(self, model_zip):
        import torch
        from stable_baselines3 import SAC
        torch.set_num_threads(1)
        self.torch = torch
        self.model = SAC.load(model_zip, device="cpu")
        self.model.policy.set_training_mode(False)
        n = np.load(norm_path(model_zip))
        self.mean, self.var = n["mean"], n["var"]
        self.eps, self.clip = float(n["epsilon"]), float(n["clip_obs"])
        assert self.mean.shape == (OBS_DIM,), "expected a one-frame (35-number) policy"

    def normalize(self, frame):
        return np.clip((frame - self.mean) / np.sqrt(self.var + self.eps), -self.clip, self.clip).astype(np.float32)

    def act_frame(self, frame):
        a, _ = self.model.predict(self.normalize(frame), deterministic=True)
        return np.clip(np.asarray(a, dtype=np.float64), -1, 1)

    def act(self, obs):
        return self.act_frame(flatten_obs(obs))
