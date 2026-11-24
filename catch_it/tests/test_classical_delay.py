"""
Author: Zwe Min Htet Aung
ABOUT: checks of the exp07 classical catchers that handle action delay (gym_dcmm/classical/catcher.py).
1. Each mode plans for the right delay: multi_read and multi_cmd none, multi_predict the spec's
   ClassicalCfg.assumed_delay_steps, multi_known_delay the throw's true delay.
2. The command the catcher steers from is the env's IK target after its previous action, so a move is sent once:
   with a fixed goal, the commanded hoop center walks to the goal and stays there, even under a 4-step delay,
   while steering from the measured (lagging) hoop pushes the command past the goal.
3. classical_multi is unchanged by the exp07 edits (same outcomes and episode lengths as stored in exp06).

Run from catch_it/:  python tests/test_classical_delay.py     (pytest also works if installed)
"""
import os, sys
CATCH_IT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [CATCH_IT, os.path.join(CATCH_IT, "gym_dcmm")]
import numpy as np
import configs.env.DcmmCfg as DcmmCfg
import configs.env.ClassicalCfg as CCfg
import eval_catch as ev
sys.path.insert(0, os.path.join(CATCH_IT, "tests"))
from make_pengze_env_reference import make_env


def run(env, name, seed):
    ctrl = ev.make_controller(name, "")
    return ev.run_episode(env, ctrl, seed, name), ctrl.catcher


def test_plan_delay():
    env = make_env()
    for seed in range(10):
        for name, want in [("classical_multi", 0), ("classical_cmd", 0),
                           ("classical_predict", CCfg.assumed_delay_steps), ("classical_known_delay", None)]:
            _, catcher = run(env, name, seed)
            want = env.act_delay_steps if want is None else want
            assert abs(catcher.plan_delay - want / env.fps) < 1e-12, (name, seed, catcher.plan_delay)
    print("plan delay: multi/cmd 0, predict {} steps, known_delay the true delay".format(CCfg.assumed_delay_steps))


def overshoot(env, from_command):
    """Hold the ball still and steer the hoop to a goal 20 cm away; return the command's largest overshoot (m)."""
    from gym_dcmm.classical.catcher import ClassicalCatcher
    env.reset(seed=0)
    catcher = ClassicalCatcher("multi_cmd" if from_command else "multi_read", env.Dcmm.model_arm, 1.0 / env.fps)
    start, _ = env.Dcmm.get_target_hoop_pose()
    goal = start.copy() + np.array([0.2, 0.0, 0.0])
    worst = 0.0
    for _ in range(25):
        center, rot = env.Dcmm.get_target_hoop_pose()
        ref = (center.copy(), rot.copy()) if from_command else (env._get_hoop_pos3d().copy(), rot.copy())
        a = catcher._servo(ref[0], ref[1], goal, rot[:, 2].copy())
        env._step_mujoco_simulation(a)
        cmd, _ = env.Dcmm.get_target_hoop_pose()
        worst = max(worst, cmd[0] - goal[0])
    return worst


def test_move_sent_once():
    env = make_env()
    saved = DcmmCfg.act_delay
    DcmmCfg.act_delay = {"arm": [5]}          # 4 steps (160 ms) on every throw
    try:
        cmd = overshoot(env, True)
        meas = overshoot(env, False)
    finally:
        DcmmCfg.act_delay = saved
    assert cmd < 0.005, "steering from the command overshot by {:.3f} m".format(cmd)
    assert meas > 0.03, "expected the measured-hoop servo to overshoot under delay, got {:.3f} m".format(meas)
    print("4-step delay, 20 cm move: command overshoot {:.1f} cm from the command, {:.1f} cm from the measured hoop"
          .format(100 * cmd, 100 * meas))


def test_multi_unchanged():
    ref = os.path.join(CATCH_IT, "results/exp06_ball_noise_delay/classical_multi.csv")
    import csv
    with open(ref) as f:
        stored = {int(r["seed"]): r for r in csv.DictReader(f)}
    env = make_env()
    for seed in range(10000, 10020):
        row, _ = run(env, "classical_multi", seed)
        assert row["success"] == int(stored[seed]["success"]) and row["steps"] == int(stored[seed]["steps"]), seed
    print("classical_multi: same outcomes and lengths as exp06 on 20 test throws")


if __name__ == "__main__":
    for t in [test_plan_delay, test_move_sent_once, test_multi_unchanged]:
        t()
    print("all classical delay tests passed")
