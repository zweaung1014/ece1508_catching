"""Select SAC on validation throws and compare it with frozen exp06 PPO locally."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
import yaml

from configs.env import DcmmCfg
from eval_catch import cfg_dict


def run(script, *args):
    subprocess.run([sys.executable, script, *args], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nn_dir", type=Path, help="Defaults to the latest outputs/sac_exp06 run")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--quick", action="store_true", help="Pipeline check on validation seeds only")
    args = parser.parse_args()
    nn = args.nn_dir
    if nn is None:
        runs = sorted(Path("outputs/sac_exp06").glob("*/*/nn"))
        if not runs:
            parser.error("No sac_exp06 run found. Specify --nn_dir.")
        nn = runs[-1]
    nn = nn.resolve()
    print(f"Evaluating {nn}", flush=True)
    ppo = Path("results/exp06_ball_noise_delay")
    original = json.loads((ppo / "rl.json").read_text(encoding="utf-8"))["env_cfg"]
    if cfg_dict(DcmmCfg) != original:
        parser.error("Environment differs from exp06. Check configs/env/DcmmCfg.py.")
    config = yaml.safe_load((nn.parent / "config.yaml").read_text(encoding="utf-8"))
    last = torch.load(nn / "last.pth", map_location="cpu", weights_only=True)
    if last.get("algo") != "SAC" or last["steps"] != config["train"]["sac"]["max_agent_steps"]:
        parser.error("Expected a completed SAC run.")
    if not args.quick and last["steps"] != 25_000_000:
        parser.error("The exp06 comparison uses 25M steps. Use --quick for a pipeline check.")
    out = nn.parent / ("quick_check" if args.quick else "comparison")
    out.mkdir(exist_ok=True)
    workers = str(args.workers)
    val, test = ("0:3", "3:8") if args.quick else ("0:500", "10000:15000")
    # Reuse exp06 selection, including the earlier-checkpoint tie break.
    cmd = [sys.executable, "validate_checkpoints.py", "--label", "sac", "--nn_dir", str(nn),
           "--csv_dir", str(out / "validation"), "--md", str(out / "validation.md"),
           "--seeds", val, "--workers", workers]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as process:
        picked = None
        for line in process.stdout:
            print(line, end="", flush=True)
            if line.startswith("BEST "):
                picked = Path(line[5:].rsplit(maxsplit=1)[0])
        if process.wait() or picked is None:
            raise SystemExit("SAC validation failed")
    for tag, checkpoint in (("sac", picked), ("ppo", ppo / "rl_policy.pth")):
        run("eval_catch.py", "--controller", "rl", "--checkpoint", str(checkpoint),
            "--tag", tag, "--out_dir", str(out), "--exp", "paired", "--seeds", test,
            "--workers", workers)
    run("analyze_results.py", "--results_dir", str(out), "--exp", "paired",
        "--ref", "rl_ppo", "--markdown", str(out / "summary.md"))


if __name__ == "__main__":
    main()
