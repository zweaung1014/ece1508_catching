"""Select an inference checkpoint on the same 500 validation throws throughout a run."""
import csv
import json
from pathlib import Path
import subprocess
import sys

import torch


class ValidationSelector:
    def __init__(self, nn_dir, workers):
        self.nn_dir = nn_dir.resolve()
        self.best = self.nn_dir / "best_validation.pth"
        self.workers = workers
        self.best_count = -1
        self.conditions = None
        if self.best.exists():
            raise FileExistsError(f"Use a fresh run directory to protect {self.best}")

    def evaluate(self, path, tag):
        # A separate process leaves the training RNGs and simulators alone.
        script = Path(__file__).resolve().parents[2] / "eval_catch.py"
        root = self.nn_dir.parent
        subprocess.run([sys.executable, str(script), "--controller", "rl",
                        "--checkpoint", str(path), "--seeds", "0:500",
                        "--workers", str(self.workers), "--out_dir", str(root),
                        "--exp", "validation", "--tag", tag],
                       cwd=script.parent, check=True, stdout=subprocess.DEVNULL)
        base = root / "validation" / f"rl_{tag}"
        meta = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
        with base.with_suffix(".csv").open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if (meta["seeds"] != "0:500" or meta["episodes"] != 500
                or Path(meta["checkpoint"]) != path
                or [int(row["seed"]) for row in rows] != list(range(500))
                or any(row["success"] not in ("0", "1") for row in rows)):
            raise ValueError(f"Incomplete or mismatched SAC validation for {path}")
        keys = ("act_delay_steps", "pos_noise_std", "vel_noise_std", "pid_gain_mean",
                "launch_r", "launch_az_deg", "target_r", "target_az_deg", "target_z")
        conditions = (meta["env_cfg"], [tuple(row[k] for k in keys) for row in rows])
        if self.conditions is not None and conditions != self.conditions:
            raise ValueError("Validation conditions changed during training")
        self.conditions = conditions
        return sum(int(row["success"]) for row in rows)

    def consider(self, path, tag):
        path = Path(path).resolve()
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("algo") != "SAC" or "replay" in state:
            raise ValueError("Pass a SAC actor checkpoint as the incumbent")
        print(f"Validating {tag} on seeds 0..499", flush=True)
        count = self.evaluate(path, tag)
        if count > self.best_count:
            state["validation"] = {"seeds": "0:500", "successes": count, "tag": tag}
            temp = self.best.with_suffix(".tmp")
            torch.save(state, temp)
            temp.replace(self.best)
            self.best_count = count
        print(f"Validation {tag} {count}/500 | selected {self.best_count}/500", flush=True)
        return count / 500
