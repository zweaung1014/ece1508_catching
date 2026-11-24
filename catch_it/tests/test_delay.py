"""
Author: Zwe Min Htet Aung
ABOUT: checks of the exp06 action delay (DcmmCfg.act_delay: 0-4 control steps of 40 ms, drawn per throw).
1. Every delay 0-4 occurs, the same seed gives the same delay, and the logged act_delay_steps matches the
   buffer length.
2. A seed gets the same throw, ball, PID gains and ball noise levels with and without the delay, so exp05
   and exp06 face the same throws (only the delay differs).
3. With delay d, the PID controller tracks the joint target the policy's action produced d steps earlier
   (during the first d steps, the first target; the ball is still held then).

Run from catch_it/:  python tests/test_delay.py     (pytest also works if installed)
"""
import os, sys
CATCH_IT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [CATCH_IT, os.path.join(CATCH_IT, "gym_dcmm")]
import numpy as np
import configs.env.DcmmCfg as DcmmCfg
sys.path.insert(0, os.path.join(CATCH_IT, "tests"))
from make_pengze_env_reference import make_env


def test_delay_draws():
    env = make_env()
    delays = []
    for seed in range(100):
        env.reset(seed=seed)
        assert env.act_delay_steps == env.action_buffer["arm"].maxlen - 1
        delays.append(env.act_delay_steps)
    assert set(delays) == {0, 1, 2, 3, 4}, "delays drawn: {}".format(sorted(set(delays)))
    env.reset(seed=7)
    assert env.act_delay_steps == delays[7], "same seed, different delay"
    print("delay draws ok: counts per delay 0-4 over 100 throws:", np.bincount(delays).tolist())


def throw_draws(env, seed):
    env.reset(seed=seed)
    return np.concatenate((env.throw_target, env.object_pos3d, env.object_vel6d, env.k_arm,
                           [env.object_radius, env.object_mass, env.object_static_time,
                            env.k_obs_object, env.k_obs_object_vel]))


def test_same_throws_without_delay():
    env = make_env()
    with_delay = [throw_draws(env, s) for s in range(20)]
    saved = DcmmCfg.act_delay
    DcmmCfg.act_delay = {"arm": [1]}
    try:
        for s in range(20):
            assert np.array_equal(throw_draws(env, s), with_delay[s]), "seed {}: the delay changed the throw".format(s)
            assert env.act_delay_steps == 0
    finally:
        DcmmCfg.act_delay = saved
    print("same throw, ball, PID gains and noise levels with and without the delay: 20 seeds")


def test_delay_lags_commands():
    env = make_env()
    rng = np.random.default_rng(0)
    seen = set()
    for seed in range(30):
        env.reset(seed=seed)
        d = env.act_delay_steps
        seen.add(d)
        targets = []
        for k in range(12):
            _, _, term, trunc, _ = env.step(rng.uniform(-1, 1, 5))
            targets.append(env.Dcmm.target_arm_qpos.copy())       # the joint target this step's action produced
            tracked = env.action_buffer["arm"][0]                  # what the PID controller follows (_get_ctrl)
            assert np.array_equal(tracked, targets[max(0, k - d)]), "seed {} step {}: not delayed by {}".format(seed, k, d)
            if term or trunc:
                break
    assert seen == {0, 1, 2, 3, 4}
    print("the PID controller follows the command from d steps ago, d = 0-4")


if __name__ == "__main__":
    for t in [test_delay_draws, test_same_throws_without_delay, test_delay_lags_commands]:
        t()
    print("all delay tests passed")
