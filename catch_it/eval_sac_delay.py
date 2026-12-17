"""Sweep fixed action delays for our deterministic SAC actor and the exp06 baselines.

Run from catch_it/:
    python eval_sac_delay.py --sac .../nn/best_validation.pth --seeds 30000:30256 --workers 4
Each seed identifies one throw, replayed once at every delay for every controller.
This evaluates frozen policies. It never trains, changes a checkpoint or edits DcmmCfg.
"""
import argparse
import contextlib
import csv
from datetime import datetime
import hashlib
import io
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

from eval_catch import (ClassicalCfg, DcmmCfg, cfg_dict, git_info, make_controller,
                        parse_seeds, run_episode)

ROOT = Path(__file__).resolve().parent
PPO = ROOT / "results/exp06_ball_noise_delay/rl_policy.pth"
DELAYS = tuple(range(8))
STEP_MS = 40
_worker = {}


def seed_list(spec):
    seeds = parse_seeds(spec)
    if not seeds or len(seeds) != len(set(seeds)) or min(seeds) < 0 or max(seeds) >= 2**32:
        raise ValueError("Use a nonempty list of distinct uint32 seeds or a start:stop range")
    return seeds


def checkpoint_info(path, expected):
    import torch
    data = path.read_bytes()
    ckpt = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if ckpt.get("algo", "PPO") != expected or not {"model", "running_mean_std"} <= ckpt.keys():
        raise ValueError(f"Expected a {expected} actor checkpoint with observation statistics at {path}")
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(data).hexdigest(),
                steps=ckpt.get("steps", ckpt.get("training_state", {}).get("agent_steps")))


def init_worker(models):
    import torch
    torch.set_num_threads(1)
    os.chdir(ROOT)
    controllers = {}
    with contextlib.redirect_stdout(io.StringIO()):
        from gym_dcmm.envs.DcmmVecEnv import DcmmVecEnv
        env = DcmmVecEnv(task="HoopCatch", object_name="object", render_per_step=False,
                         viewer=False, imshow_cam=False, camera_name=["top"],
                         render_mode="rgb_array", env_time=2.5, steps_per_policy=20)
        if 1000 / env.fps != STEP_MS:
            raise RuntimeError("Unexpected policy period")
        for name, info in models.items():
            if name == "classical_multi":
                controllers[name] = make_controller(name, "")
                continue
            data = Path(info["path"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != info["sha256"]:
                raise RuntimeError(f"{name} checkpoint changed while loading")
            controllers[name] = make_controller("rl", io.BytesIO(data))
    _worker.update(env=env, controllers=controllers)


def run_seed(seed):
    rows = []
    original = DcmmCfg.act_delay
    try:
        for delay in DELAYS:
            # In this env the newest target occupies one slot, even at zero delay.
            DcmmCfg.act_delay = {"arm": [delay + 1]}
            for name, ctrl in _worker["controllers"].items():
                row = run_episode(_worker["env"], ctrl, seed, name)
                if row["act_delay_steps"] != delay:
                    raise RuntimeError(f"Requested {delay} steps, got {row['act_delay_steps']}")
                rows.append(row)
    finally:
        DcmmCfg.act_delay = original
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sac", type=Path, required=True, help="Native SAC actor checkpoint")
    parser.add_argument("--sac-only", action="store_true", help="Omit PPO and classical_multi")
    parser.add_argument("--seeds", default="30000:30256", help="start:stop (exclusive) or comma list")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, help="New directory for raw data, summaries and plots")
    args = parser.parse_args()
    seeds = seed_list(args.seeds)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if list(DcmmCfg.act_delay["arm"]) != [1, 2, 3, 4, 5]:
        parser.error("Expected the exp06 training delay range of 0-4 steps")
    models = {"sac": checkpoint_info(args.sac, "SAC")}
    if not args.sac_only:
        models.update(ppo=checkpoint_info(PPO, "PPO"), classical_multi=None)
    out = args.out_dir or ROOT / "outputs/sac_delay_eval" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out.mkdir(parents=True, exist_ok=False)
    commit, dirty = git_info()
    spec = dict(models=models, seeds=seeds, delays=DELAYS, step_ms=STEP_MS,
                git_commit=commit, git_dirty=dirty, env_cfg=cfg_dict(DcmmCfg),
                classical_cfg=cfg_dict(ClassicalCfg), workers=args.workers)
    (out / "run.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print(f"{out.resolve()}\n{len(seeds)} paired seeds x {len(DELAYS)} delays x {len(models)} controllers",
          flush=True)
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(args.workers, len(seeds)),
                             mp_context=mp.get_context("spawn"), initializer=init_worker,
                             initargs=(models,)) as pool, (out / "episodes.csv").open("x", newline="") as f:
        for i, rows in enumerate(pool.map(run_seed, seeds), 1):
            if i == 1:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            if i == 1 or i % 8 == 0 or i == len(seeds):
                print(f"{i}/{len(seeds)} paired seeds in {time.perf_counter()-start:.1f}s", flush=True)

    from plot_sac_delay import report
    report(out)


if __name__ == "__main__":
    main()
