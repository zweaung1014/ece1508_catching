"""
Author: Zwe Min Htet Aung
ABOUT: checks of the exp08 SAC code (gym_dcmm/algs/sac_hoop.py, eval_catch.py --controller sac).
1. The SAC observation is the PPO policy's: the same 35 numbers in the same order (eval_catch.RLController).
2. A saved snapshot gives, through eval_catch's SACController, exactly the action stable-baselines3 itself
   gives (VecNormalize-normalized input, deterministic predict) for the same raw observation.
3. --act_delay sets the per-throw delay draw: 1 gives no delay, 1,2,3,4,5 gives 0-4 steps, and a seed draws
   the same throw whatever the delay setting.

Run from catch_it/:  python tests/test_sac.py     (pytest also works if installed)
"""
import os, sys, tempfile
CATCH_IT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [CATCH_IT, os.path.join(CATCH_IT, "gym_dcmm")]
os.chdir(CATCH_IT)
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from gym_dcmm.algs import sac_hoop


def test_frame_order():
    import eval_catch
    assert sac_hoop.FRAME_KEYS == eval_catch.RLController.FRAME_KEYS
    env = sac_hoop.make_hoop_env(act_delay=[1])
    obs, _ = env.reset(seed=3)
    raw = env.unwrapped._get_obs()
    assert obs.shape == (35,) and sac_hoop.flatten_obs(raw).shape == (35,)
    # the env's own observation noise makes two reads differ; the noise-free parts must agree exactly
    assert np.allclose(obs[9:21], sac_hoop.flatten_obs(raw)[9:21])   # arm joint pos/vel (exact readings)


class _Box(gym.Env):
    observation_space = spaces.Box(-np.inf, np.inf, shape=(35,), dtype=np.float32)
    action_space = spaces.Box(-1, 1, shape=(5,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return (self.np_random.normal(size=35) * 3 + 1).astype(np.float32), {}

    def step(self, a):
        return (self.np_random.normal(size=35) * 3 + 1).astype(np.float32), float(-np.sum(a ** 2)), False, False, {}


def test_snapshot_action_matches_sb3():
    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    import eval_catch
    venv = VecNormalize(DummyVecEnv([_Box]), norm_obs=True, norm_reward=False, clip_obs=10.0)
    model = SAC("MlpPolicy", venv, learning_starts=50, seed=0, device="cpu",
                policy_kwargs=dict(net_arch=[256, 128], activation_fn=torch.nn.ELU))
    model.learn(300)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "ep_1_step_0000m_sac.zip")
        model.save(path)
        rms = venv.obs_rms
        np.savez(sac_hoop.norm_path(path), mean=rms.mean, var=rms.var, count=rms.count,
                 epsilon=venv.epsilon, clip_obs=venv.clip_obs)
        ctrl = eval_catch.make_controller("sac", path)
        rng = np.random.default_rng(1)
        for _ in range(20):
            raw = (rng.normal(size=35) * 3 + 1).astype(np.float32)
            want, _ = model.predict(venv.normalize_obs(raw[None]), deterministic=True)
            got = ctrl.policy.act_frame(raw)
            assert np.allclose(got, want[0], atol=1e-6), (got, want[0])
            assert np.all(np.abs(got) <= 1)


def test_act_delay_override():
    env = sac_hoop.make_hoop_env(act_delay=[1]).unwrapped
    no_delay = []
    for seed in range(40):
        env.reset(seed=seed)
        no_delay.append((env.act_delay_steps, env.throw_target.copy()))
    assert {d for d, _ in no_delay} == {0}
    env = sac_hoop.make_hoop_env(act_delay=[1, 2, 3, 4, 5]).unwrapped
    delays = []
    for seed in range(40):
        env.reset(seed=seed)
        delays.append(env.act_delay_steps)
        assert np.allclose(env.throw_target, no_delay[seed][1]), "the throw must not depend on the delay setting"
    assert set(delays) == {0, 1, 2, 3, 4}, sorted(set(delays))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
