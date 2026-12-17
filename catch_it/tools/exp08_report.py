"""
Author: Zwe Min Htet Aung
ABOUT: exp08 report: SAC2 (SAC trained with delay 0-4) against RL1, RL2 (PPO) and classical_multi on the same
test throws (seeds 10000-14999), in three test settings: no delay, delay 0-4, delay 0-7. Catch rates with 95%
CIs, paired exact McNemar tests, catch rate by delay step, and training curves (SAC training and validation
catch vs PPO's exp06 validation curve, with classical_multi on the same validation throws).
Usage (from catch_it/):  python tools/exp08_report.py --run_dir outputs/sac_exp08/<date>/<time>
Writes results/exp08_sac/summary.md and results/exp08_sac/training_curves.png
"""
import os, sys, argparse, glob, json, re
CATCH_IT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CATCH_IT)
os.chdir(CATCH_IT)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze_results import wilson, mcnemar

RES = "results/exp08_sac"
P = "results/project_results"
E6 = "results/exp06_ball_noise_delay"
# (setting label, {controller: csv})
SETTINGS = [
    ("No delay", {"Classical (classical_multi)": P + "/classical_multi_nodelay.csv", "RL1 (PPO, trained no delay)": P + "/rl1_nodelay.csv",
                  "RL2 (PPO, trained delay 0-4)": P + "/rl2_nodelay.csv", "SAC2 (SAC, trained delay 0-4)": RES + "/sac_nodelay.csv"}),
    ("Delay 0-4", {"Classical (classical_multi)": P + "/classical_multi_delay.csv", "RL1 (PPO, trained no delay)": P + "/rl1_delay.csv",
                   "RL2 (PPO, trained delay 0-4)": P + "/rl2_delay.csv", "SAC2 (SAC, trained delay 0-4)": RES + "/sac_delay04.csv"}),
    ("Delay 0-7", {"Classical (classical_multi)": E6 + "/classical_multi.csv", "RL1 (PPO, trained no delay)": RES + "/rl1_delay07.csv",
                   "RL2 (PPO, trained delay 0-4)": E6 + "/rl_rl.csv", "SAC2 (SAC, trained delay 0-4)": RES + "/sac_delay07.csv"}),
]
SAC = "SAC2 (SAC, trained delay 0-4)"


def pct(x):
    return "{:.1f}%".format(100 * x)


def fmt_p(p):
    return "{:.2g}".format(p) if p >= 1e-300 else "<1e-300"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default="", help="the SAC training run (for the training curves)")
    ap.add_argument("--val_dir", default="outputs/exp08_val/sac", help="validation JSONs of the SAC snapshots")
    ap.add_argument("--ref_json", default="outputs/exp08_val/val_ref/classical_multi.json")
    args = ap.parse_args()
    out = ["# exp08 results: SAC in place of PPO\n",
           "Made by `tools/exp08_report.py`. Test throws 10000-14999, every controller on the same throws "
           "and the same per-throw delays; paired exact McNemar tests.\n"]
    for label, files in SETTINGS:
        dfs = {k: pd.read_csv(v).set_index("seed") for k, v in files.items() if os.path.exists(v)}
        if SAC not in dfs:
            continue
        ref = dfs[SAC]
        for k, d in dfs.items():
            assert (d.index == ref.index).all() and (d.act_delay_steps == ref.act_delay_steps).all(), \
                "{} is not on the same throws/delays as SAC2 ({})".format(k, label)
        out.append("\n## {}\n\n| Controller | Catch | 95% CI | Only SAC2 caught | Only this caught | p (vs SAC2) |\n|---|---|---|---|---|---|".format(label))
        for k, d in dfs.items():
            n, c = len(d), int(d.success.sum())
            lo, hi = wilson(c, n)
            if k == SAC:
                out.append("| **{}** | **{}** | {}-{} | | | |".format(k, pct(c / n), pct(lo), pct(hi)))
            else:
                only_sac, only_k, p = mcnemar(ref.success.values, d.success.values)
                out.append("| {} | {} | {}-{} | {} | {} | {} |".format(k, pct(c / n), pct(lo), pct(hi), only_sac, only_k, fmt_p(p)))
        if ref.act_delay_steps.nunique() > 1:
            steps = sorted(ref.act_delay_steps.unique())
            out.append("\nBy delay (steps of 40 ms):\n\n| Controller | " + " | ".join(str(s) for s in steps) +
                       " |\n|---|" + "---|" * len(steps))
            for k, d in dfs.items():
                g = d.groupby("act_delay_steps").success.mean()
                out.append("| {} | ".format(k) + " | ".join(pct(g[s]) for s in steps) + " |")
            out.append("| throws | " + " | ".join(str(int((ref.act_delay_steps == s).sum())) for s in steps) + " |")
    with open(os.path.join(RES, "summary.md"), "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))

    # Training curves
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if args.run_dir and os.path.exists(os.path.join(args.run_dir, "progress.csv")):
        pr = pd.read_csv(os.path.join(args.run_dir, "progress.csv"))
        if "rollout/train_catch" in pr:
            ax.plot(pr["time/total_timesteps"] / 1e6, pr["rollout/train_catch"], color="#9ecae1",
                    label="SAC2 training (stochastic, last 400 episodes)")
    rows = []
    for j in glob.glob(os.path.join(args.val_dir, "sac_*.json")):
        m = json.load(open(j))
        name = os.path.basename(m["checkpoint"])
        s = re.search(r"_step_(\d+)m_", name)
        if s:
            rows.append((int(s.group(1)), m["catch_rate"], m["episodes"]))
    if rows:
        rows.sort()
        x = np.array([r[0] for r in rows]); y = np.array([r[1] for r in rows])
        ci = np.array([wilson(round(r[1] * r[2]), r[2]) for r in rows])
        ax.errorbar(x, y, yerr=[y - ci[:, 0], ci[:, 1] - y], color="#08519c", marker="o", capsize=3,
                    label="SAC2 validation (500 throws, delay 0-4)")
        pd.DataFrame({"step_M": x, "val_catch": y, "lo": ci[:, 0], "hi": ci[:, 1]}).to_csv(
            os.path.join(RES, "training_curves_val.csv"), index=False)
    ppo = pd.read_csv(os.path.join(E6, "training_curves_val.csv"))
    ax.errorbar(ppo.step / 1e6, ppo.val_catch, yerr=[ppo.val_catch - ppo.lo, ppo.hi - ppo.val_catch], color="#d94801",
                marker="s", capsize=3, label="RL2 / PPO validation (exp06, same throws)")
    if os.path.exists(args.ref_json):
        r = json.load(open(args.ref_json))["catch_rate"]
        ax.axhline(r, color="grey", ls="--", label="classical_multi on the same throws ({})".format(pct(r)))
    ax.set_xlabel("training steps (millions)"); ax.set_ylabel("catch rate"); ax.set_ylim(0, 1.02)
    ax.set_title("SAC vs PPO, trained and validated with delay 0-4"); ax.grid(alpha=0.3); ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(RES, "training_curves.png"), dpi=150)
    print("saved", os.path.join(RES, "summary.md"), os.path.join(RES, "training_curves.png"))


if __name__ == "__main__":
    main()
