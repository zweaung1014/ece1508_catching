"""
Author: Zwe Min Htet Aung
ABOUT: evaluate any HoopCatch controller on a fixed list of seeds, so every controller faces exactly the
same throws (same seed -> same throw, ball, disturbances, PID gains and noise sequence).
The env runs as configured in DcmmCfg; every throw draws its own ball noise levels, PID gains and action delay
(exp05: no delay; exp06 and exp07: 0-4 steps; no drag or wind, their columns stay at 0), and each CSV row logs the values it got. Writes one CSV row per episode, plus a JSON file
with the run settings (env and catcher config, git commit).

Controllers:
  random            untrained-policy stand-in: N(0, 1) actions, clipped
  oracle            the env's privileged scripted controller (knows the aim point before release)
  rl                a PPO checkpoint, mean action (needs --checkpoint)
  sac               a SAC snapshot from train_sac.py (exp08), deterministic action tanh(mean) (needs --checkpoint .zip)
  classical_single  parabola from one read after release, open loop on the ball
  classical_multi   parabola re-fitted to every read, re-planned every step
  classical_perfect diagnostic: path from the true release state, gravity, drag and wind
  classical_cmd     classical_multi steered from its own last command (exp07: does not re-send moves under delay)
  classical_predict classical_cmd that also plans for the delay given in the robot's spec (ClassicalCfg)
  classical_known_delay  classical_predict told each throw's true delay (privileged ceiling, not a fair competitor)

Usage (from catch_it/, env active):
  python eval_catch.py --exp exp03_harder --controller classical_multi         # test seeds 10000-14999
  python eval_catch.py --exp exp03_harder --controller rl --checkpoint outputs/<run>/nn/best.pth
  python eval_catch.py --exp scratch --controller oracle --seeds 0:500          # validation seeds
  python eval_catch.py --exp scratch --controller classical_single --seeds 10000:10010 --viewer --workers 1
  python eval_catch.py --exp scratch --controller classical_cmd --ccfg_json results/exp07_classical_delay/classical_tuned.json
Output: results/<exp>/<controller>[_<tag>].csv and .json
--ccfg_json: ClassicalCfg overrides per controller, {"classical_cmd": {"settle_time": 0.05, ...}, ...} (exp07 tuning)
--act_delay: DcmmCfg.act_delay['arm'] for this run instead of the config file's, e.g. 1 (no delay), 1,2,3,4,5 (0-4 steps),
  1,2,3,4,5,6,7,8 (0-7 steps) (exp08; recorded in the .json's env_cfg)
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
CATCH_IT = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [CATCH_IT, os.path.join(CATCH_IT, "gym_dcmm")]
import argparse
import csv
import json
import math
import multiprocessing as mp
import subprocess
import time
import numpy as np
import configs.env.DcmmCfg as DcmmCfg
import configs.env.ClassicalCfg as ClassicalCfg

CLASSICAL_MODES = {"classical_single": "single_read", "classical_multi": "multi_read",
                   "classical_perfect": "perfect_state", "classical_cmd": "multi_cmd",
                   "classical_predict": "multi_predict", "classical_known_delay": "multi_known_delay"}
CONTROLLERS = ["random", "oracle", "rl", "sac"] + list(CLASSICAL_MODES)


def apply_ccfg(controller, ccfg_json):
    """Set the ClassicalCfg overrides stored for this controller in ccfg_json (if any); returns them."""
    if not ccfg_json:
        return {}
    with open(ccfg_json) as f:
        over = json.load(f).get(controller, {})
    for k, v in over.items():
        if not hasattr(ClassicalCfg, k):
            raise KeyError("ClassicalCfg has no setting " + k)
        setattr(ClassicalCfg, k, v)
    return over
TEST_SEEDS = (10000, 15000)
OUTCOME_NAMES = ["none", "catch", "ball_floor", "ball_robot", "collision", "timeout"]


# ---------------------------------------------------------------------------- controllers
class RandomController:
    def reset(self, env, seed):
        # Own generator: drawing from np.random would shift the env's noise sequence
        self.rng = np.random.default_rng(seed)

    def act(self, obs, env):
        return np.clip(self.rng.normal(0.0, 1.0, 5), -1, 1)


class OracleController:
    def reset(self, env, seed):
        pass

    def act(self, obs, env):
        return env.oracle_action()


class RLController:
    """
    Mean action of a PPO checkpoint from Pengze's trainer (gym_dcmm/algs/ppo_dcmm/ppo_dcmm_hoop.py): one
    observation frame of 35 numbers in the trainer's obs2tensor order, normalized with the checkpoint's
    running mean/std, through the actor; tanh mean, clipped to [-1, 1] like the trainer does for the env.
    tests/test_ball_noise.py checks that this gives the trainer's own action.
    """
    FRAME_KEYS = [("hoop", "pos3d"), ("hoop", "axis3d"), ("hoop", "v_lin_3d"),
                  ("arm", "joint_pos"), ("arm", "joint_vel"),
                  ("object", "pos3d"), ("object", "v_lin_3d"), ("object", "rel_pos3d"), ("prev_action",)]

    def __init__(self, checkpoint):
        import torch
        import yaml
        from gym_dcmm.algs.ppo_dcmm.models_hoop import ActorCritic
        from gym_dcmm.algs.ppo_dcmm.utils import RunningMeanStd
        self.torch = torch
        ckpt = torch.load(checkpoint, map_location="cpu")
        sd = ckpt["model"]
        # Read the network shape from the checkpoint, so a changed MLP size still loads
        layers = sorted(int(k.split(".")[2]) for k in sd if k.startswith("actor_mlp.mlp.") and k.endswith(".weight"))
        units = [sd["actor_mlp.mlp.{}.weight".format(i)].shape[0] for i in layers]
        obs_dim = sd["actor_mlp.mlp.{}.weight".format(layers[0])].shape[1]
        assert obs_dim == 35, "expected a one-frame (35-number) policy, got input {}".format(obs_dim)
        # The log-std bounds only matter for training; the mean action does not use them
        net = yaml.safe_load(open(os.path.join(CATCH_IT, "configs", "train", "DcmmPPO.yaml")))["network"]
        self.model = ActorCritic({"actor_units": units, "actions_num": sd["mu.weight"].shape[0],
                                  "input_shape": (obs_dim,),
                                  "separate_value_mlp": any(k.startswith("value_mlp.") for k in sd),
                                  "log_std_min": net["log_std_min"], "log_std_max": net["log_std_max"],
                                  "raw_mean_soft_bound": net["raw_mean_soft_bound"]})
        self.model.load_state_dict(sd)
        self.model.eval()
        self.rms = RunningMeanStd((obs_dim,))
        self.rms.load_state_dict(ckpt["running_mean_std"])
        self.rms.eval()

    def reset(self, env, seed):
        pass

    def act(self, obs, env):
        frame = np.concatenate([obs[k[0]] if len(k) == 1 else obs[k[0]][k[1]] for k in self.FRAME_KEYS])
        x = self.torch.tensor(frame[None], dtype=self.torch.float32)
        with self.torch.no_grad():
            a = self.model.act_inference({"obs": self.rms(x)})
        return np.clip(a[0].numpy().astype(np.float64), -1, 1)


class SACController:
    """A SAC snapshot from train_sac.py (exp08): the same 35-number frame as RLController, normalized with the
    snapshot's running mean/var, deterministic action. tests/test_sac.py checks it against SB3's own predict."""

    def __init__(self, checkpoint):
        from gym_dcmm.algs.sac_hoop import SACPolicy
        self.policy = SACPolicy(checkpoint)

    def reset(self, env, seed):
        pass

    def act(self, obs, env):
        return self.policy.act(obs)


class ClassicalController:
    def __init__(self, mode):
        self.mode = mode
        self.catcher = None

    def reset(self, env, seed):
        from gym_dcmm.classical.catcher import ClassicalCatcher
        if self.catcher is None:
            self.catcher = ClassicalCatcher(self.mode, env.Dcmm.model_arm, 1.0 / env.fps)
        self.catcher.reset()

    def act(self, obs, env):
        privileged, command = None, None
        if self.mode == "perfect_state" and env.throw_time is not None:
            privileged = {"p0": env.object_pos3d - env.arm_base_pos, "v0": env.object_vel6d[:3].copy(),
                          "g": -env.Dcmm.model.opt.gravity[2], "k": env.object_damping / env.object_mass,
                          "a_wind": env.wind_force / env.object_mass, "t_throw": env.throw_time}
        if self.mode == "multi_known_delay":
            privileged = {"delay_steps": env.act_delay_steps}
        if self.catcher.from_command:
            # The IK target the catcher's last action produced (the controller's own command, not a sensor)
            center, rot = env.Dcmm.get_target_hoop_pose()
            command = (center.copy(), rot.copy())
        return self.catcher.act(obs, privileged, command)


def make_controller(name, checkpoint):
    if name == "random":
        return RandomController()
    if name == "oracle":
        return OracleController()
    if name == "rl":
        return RLController(checkpoint)
    if name == "sac":
        return SACController(checkpoint)
    return ClassicalController(CLASSICAL_MODES[name])


# ---------------------------------------------------------------------------- episodes
def run_episode(env, ctrl, seed, controller_name):
    obs, info = env.reset(seed=seed)
    ctrl.reset(env, seed)
    dt = 1.0 / env.fps
    hoop = [env._get_hoop_pos3d().copy()]
    axis = [env._get_hoop_axis().copy()]
    prev_a = np.zeros(5)
    smooth, ret, steps, done = 0.0, 0.0, 0, False
    while not done:
        a = np.asarray(ctrl.act(obs, env), dtype=np.float64)
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
        steps += 1
        ret += r
        smooth += float(np.sum((np.clip(a, -1, 1) - prev_a) ** 2))
        prev_a = np.clip(a, -1, 1)
        hoop.append(env._get_hoop_pos3d().copy())
        axis.append(env._get_hoop_axis().copy())
    hoop = np.array(hoop)

    # Throw (privileged, for analysis only)
    from gym_dcmm.classical.ballistic import DragPath
    launch = env.object_pos3d - env.arm_base_pos
    v0 = env.object_vel6d[:3].copy()
    g = -env.Dcmm.model.opt.gravity[2]
    drag_rate = env.object_damping / env.object_mass       # 1/s; speed decays as exp(-drag_rate t)
    a_wind = env.wind_force / env.object_mass                # m/s^2
    target = env.throw_target
    v_arr = env.throw_arrival_vel
    # Wind across / along the throw's horizontal direction (along > 0 pushes the ball forward)
    heading = (target - launch)[0:2] / np.linalg.norm((target - launch)[0:2])
    wind_along = float(np.dot(env.wind_force[0:2], heading))
    wind_across = float(abs(env.wind_force[0] * heading[1] - env.wind_force[1] * heading[0]))
    # Distance between the true path and the aim point (closest approach); ~0 when the throw is aimed
    # with the drag and wind (DcmmCfg.aim_with_disturbances), else how far they carried the ball
    ts = np.linspace(0.0, 1.5 * env.throw_flight_time, 1501)
    aim_miss = float(np.min(np.linalg.norm(DragPath(launch, v0, 0.0, g, drag_rate, a_wind).position(ts) - target,
                                           axis=1)))
    pid_gain = env.k_arm * (DcmmCfg.k_arm[1] - DcmmCfg.k_arm[0]) + DcmmCfg.k_arm[0]   # per-joint scale
    row = {
        "seed": seed, "controller": controller_name,
        # Per-throw disturbances
        "pos_noise_std": env.k_obs_object, "vel_noise_std": env.k_obs_object_vel,
        "drag_b": env.object_damping, "drag_rate": drag_rate,
        "wind_N": float(np.linalg.norm(env.wind_force)), "crosswind_N": wind_across, "tailwind_N": wind_along,
        "act_delay_steps": env.act_delay_steps,
        "pid_gain_mean": float(np.mean(pid_gain)), "pid_gain_min": float(np.min(pid_gain)),
        "aim_miss": aim_miss,
        "outcome": OUTCOME_NAMES[info["outcome"]], "success": int(info["success"]),
        "steps": steps, "episode_time": round(info["env_time"], 4), "return": ret,
        "min_ball_dist": info["min_ball_dist"], "min_path_dist": info["min_path_dist"],
        "rim_hits": info["rim_hits"], "ik_fails": info["ik_fails"],
        "flight_time": env.throw_flight_time, "gravity": g, "throw_time": env.throw_time if env.throw_time is not None else np.nan,
        "static_time": env.object_static_time, "ball_radius": env.object_radius, "ball_mass": env.object_mass,
        "launch_r": math.hypot(launch[0], launch[1]), "launch_az_deg": math.degrees(math.atan2(launch[0], launch[1])),
        "launch_z": launch[2],
        "target_r": math.hypot(target[0], target[1]), "target_az_deg": math.degrees(math.atan2(target[0], target[1])),
        "target_z": target[2],
        "launch_speed": float(np.linalg.norm(v0)), "arrival_speed": float(np.linalg.norm(v_arr)),
        "arrival_angle_deg": math.degrees(math.atan2(-v_arr[2], math.hypot(v_arr[0], v_arr[1]))),
        "home_to_target": float(np.linalg.norm(target - hoop[0])),
        "hoop_travel": float(np.sum(np.linalg.norm(np.diff(hoop, axis=0), axis=1))),
        "action_smooth": smooth / max(steps, 1),
    }

    # Classical diagnostics: prediction error, tracking error, timing
    log = getattr(getattr(ctrl, "catcher", None), "log", None)
    keys = ["release_detect_delay", "decision_delay", "n_reads", "n_reselect", "t_star_after_release", "slack",
            "feasible", "in_region", "g_hat", "pred_err", "pred_err_perp", "hoop_err_at_tstar", "axis_err_at_tstar_deg"]
    row.update({k: np.nan for k in keys})
    if log is not None and env.throw_time is not None and not np.isnan(log["t_star"]):
        truth = DragPath(launch, v0, env.throw_time, g, drag_rate, a_wind)   # the ball's true path, drag and wind included
        t_star = log["t_star"]
        p_true = truth.position(t_star)
        d_true = truth.direction(t_star)
        err = log["p_star"] - p_true
        k = int(np.clip(round(t_star / dt), 0, len(hoop) - 1))   # hoop pose at the planned catch time (or the last one)
        row.update({
            "release_detect_delay": log["release_detect_time"] - env.throw_time,
            "decision_delay": log["decision_time"] - env.throw_time,
            "n_reads": log["n_reads"], "n_reselect": log["n_reselect"],
            "t_star_after_release": t_star - env.throw_time, "slack": log["slack"],
            "feasible": int(log["feasible"]), "in_region": int(log["in_region"]), "g_hat": log["g_hat"],
            "pred_err": float(np.linalg.norm(err)),
            "pred_err_perp": float(np.linalg.norm(err - np.dot(err, d_true) * d_true)),  # miss across the ball's path
            "hoop_err_at_tstar": float(np.linalg.norm(hoop[k] - log["p_star"])),
            "axis_err_at_tstar_deg": math.degrees(math.acos(np.clip(np.dot(axis[k], log["n_star"]), -1, 1))),
        })
    return row


# ---------------------------------------------------------------------------- workers
_W = {}


def _init_worker(controller, checkpoint, viewer, ccfg_json="", act_delay=None):
    apply_ccfg(controller, ccfg_json)
    if act_delay:
        from gym_dcmm.algs.sac_hoop import set_act_delay
        set_act_delay(act_delay)
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):   # the env and the normalizer print on construction
        from gym_dcmm.envs.DcmmVecEnv import DcmmVecEnv
        _W["env"] = DcmmVecEnv(task="HoopCatch", object_name="object", render_per_step=False, viewer=viewer,
                               imshow_cam=False, camera_name=["top"], render_mode="rgb_array",
                               env_time=2.5, steps_per_policy=20)
        _W["ctrl"] = make_controller(controller, checkpoint)
    _W["controller"] = controller


def _run_chunk(seeds):
    return [run_episode(_W["env"], _W["ctrl"], s, _W["controller"]) for s in seeds]


def parse_seeds(text):
    if ":" in text:
        a, b = text.split(":")
        return list(range(int(a), int(b)))
    return [int(s) for s in text.split(",")]


def git_info():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=CATCH_IT, text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD"], cwd=CATCH_IT) != 0
        return commit, dirty
    except Exception:
        return "unknown", True


def _jsonable(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


def cfg_dict(module):
    """The numeric settings of a config module (paths and imports left out)."""
    return {k: _jsonable(v) for k, v in vars(module).items()
            if not k.startswith("_") and isinstance(v, (int, float, bool, np.ndarray, dict, list))}


def main():
    parser = argparse.ArgumentParser(description="Evaluate a HoopCatch controller on fixed seeds")
    parser.add_argument("--controller", required=True, choices=CONTROLLERS)
    parser.add_argument("--exp", required=True, help="experiment name; results go to <out_dir>/<exp>/")
    parser.add_argument("--seeds", default="{}:{}".format(*TEST_SEEDS),
                        help="a:b (range) or a,b,c. Test set 10000:15000, validation 0:500")
    parser.add_argument("--checkpoint", default="", help="PPO checkpoint (.pth) for --controller rl, SAC (.zip) for sac")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--viewer", action="store_true", help="watch in the MuJoCo viewer (forces --workers 1)")
    parser.add_argument("--tag", default="", help="suffix of the output file name")
    parser.add_argument("--out_dir", default=os.path.join(CATCH_IT, "results"))
    parser.add_argument("--ccfg_json", default="", help="ClassicalCfg overrides per controller (exp07 tuning)")
    parser.add_argument("--act_delay", default="", help="DcmmCfg.act_delay['arm'] values, e.g. 1 or 1,2,3,4,5 "
                        "(default: the config file's)")
    args = parser.parse_args()
    ccfg_over = apply_ccfg(args.controller, args.ccfg_json)   # here too, so the .json records them
    act_delay = None
    if args.act_delay:
        from gym_dcmm.algs.sac_hoop import parse_delay, set_act_delay
        act_delay = parse_delay(args.act_delay)
        set_act_delay(act_delay)                              # here too, so the .json records it
    if args.controller in ("rl", "sac") and not args.checkpoint:
        parser.error("--controller {} needs --checkpoint".format(args.controller))
    if args.checkpoint:
        args.checkpoint = os.path.abspath(args.checkpoint)
    seeds = parse_seeds(args.seeds)
    workers = 1 if args.viewer else max(1, min(args.workers, len(seeds)))
    commit, dirty = git_info()
    if dirty:
        print("WARNING: uncommitted changes; the .json cannot pin the code that made these results "
              "(commit first for results you keep)", file=sys.stderr)

    t0 = time.time()
    rows = []
    if workers == 1:
        _init_worker(args.controller, args.checkpoint, args.viewer, args.ccfg_json, act_delay)
        for i, s in enumerate(seeds):
            rows.append(run_episode(_W["env"], _W["ctrl"], s, args.controller))
            print("seed {}: {} | catch rate {:.3f} ({}/{})".format(
                s, rows[-1]["outcome"], np.mean([r["success"] for r in rows]), i + 1, len(seeds)), flush=True)
    else:
        n_chunks = min(len(seeds), workers * 8)
        chunks = [list(c) for c in np.array_split(seeds, n_chunks) if len(c)]
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers, initializer=_init_worker,
                      initargs=(args.controller, args.checkpoint, False, args.ccfg_json, act_delay)) as pool:
            for chunk_rows in pool.imap_unordered(_run_chunk, chunks):
                rows.extend(chunk_rows)
                print("{}/{} episodes | catch rate {:.3f} | {:.0f} s".format(
                    len(rows), len(seeds), np.mean([r["success"] for r in rows]), time.time() - t0), flush=True)
    rows.sort(key=lambda r: r["seed"])

    out_dir = os.path.join(args.out_dir, args.exp)
    os.makedirs(out_dir, exist_ok=True)
    name = args.controller + ("_" + args.tag if args.tag else "")
    csv_path = os.path.join(out_dir, name + ".csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    meta = {
        "controller": args.controller, "exp": args.exp,
        "seeds": args.seeds, "episodes": len(rows), "checkpoint": args.checkpoint,
        "git_commit": commit, "git_dirty": dirty, "wall_time_s": round(time.time() - t0, 1),
        "catch_rate": float(np.mean([r["success"] for r in rows])),
        "env_cfg": cfg_dict(DcmmCfg),
        "classical_cfg": cfg_dict(ClassicalCfg),
        "classical_overrides": ccfg_over, "ccfg_json": args.ccfg_json, "act_delay_arg": args.act_delay,
    }
    with open(os.path.join(out_dir, name + ".json"), "w") as f:
        json.dump(meta, f, indent=2)
    outcomes = {n: sum(r["outcome"] == n for r in rows) for n in OUTCOME_NAMES[1:]}
    print("\n{} | {} | {} episodes | catch rate {:.3f} | {}".format(
        args.controller, args.exp, len(rows), meta["catch_rate"], outcomes))
    print("saved", csv_path)


if __name__ == "__main__":
    main()
