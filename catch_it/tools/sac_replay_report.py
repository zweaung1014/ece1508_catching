"""Rebuild tables and the training figure from the archived Replay-Q2 data.

Run python tools/sac_replay_report.py from catch_it/. No training or test rollout.
"""
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analyze_results import mcnemar, wilson
from plot_sac_delay import summarize, THROW_FIELDS

OUT = ROOT / "results/sac_replay_q2"
SAC = "SAC Replay-Q2"
REFERENCES = {"PPO (RL2)": "rl2_delay", "Classical": "classical_multi_delay", "PPO (RL1)": "rl1_delay"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def interval(k, n):
    lo, hi = wilson(k, n)
    return f"{max(0, lo):.1%}–{min(1, hi):.1%}"


def standard_test(spec):
    """Make sure both policies faced the same draws before counting discordant pairs."""
    sources = {SAC: OUT / "rl_sac"}
    sources.update({name: ROOT / "results/project_results" / tag for name, tag in REFERENCES.items()})
    frames = {}
    fields = THROW_FIELDS + ["act_delay_steps"]
    for name, path in sources.items():
        meta = read_json(path.with_suffix(".json"))
        data = pd.read_csv(path.with_suffix(".csv")).sort_values("seed").reset_index(drop=True)
        if (meta["seeds"] != "10000:15000" or meta["env_cfg"] != spec["env_cfg"]
                or meta["classical_cfg"] != spec["classical_cfg"]
                or not np.array_equal(data.seed, np.arange(10000, 15000))
                or not data.success.isin([0, 1]).all()
                or not np.isclose(data.success.mean(), meta["catch_rate"])):
            raise ValueError(f"Invalid test data for {name}")
        if frames:
            np.testing.assert_allclose(data[fields], frames[SAC][fields], rtol=1e-10, atol=1e-10)
        frames[name] = data
    return frames


def summary(spec):
    frames = standard_test(spec)
    lines = ["# Replay-Q2 test results", "", "## Random delay from 0 to 4 steps", "",
             "Each controller faced the same 5,000 throws, seeds 10000–14999. Each throw had one delay. "
             "The intervals are 95% Wilson intervals. The two-sided exact McNemar tests compare the "
             "discordant pairs with SAC. The p-values are descriptive and unadjusted.", "",
             "| Controller | Caught | Rate | 95% CI | SAC only | Other only | p |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, frame in frames.items():
        n, k = len(frame), int(frame.success.sum())
        a, b, p = mcnemar(frames[SAC].success, frame.success)
        counts = "— | — | —" if name == SAC else f"{a} | {b} | {p:.3g}"
        lines.append(f"| {name} | {k:,}/{n:,} | {k/n:.2%} | {interval(k,n)} | {counts} |")
    lines += ["", "### Catch rate by assigned delay", "",
              "| Controller | 0 | 1 | 2 | 3 | 4 |", "|---|---:|---:|---:|---:|---:|"]
    for name, frame in frames.items():
        g = frame.groupby("act_delay_steps").success
        lines.append(f"| {name} | " + " | ".join(f"{x:.2%}" for x in g.mean()) + " |")
    lines += ["| Throws per controller | " + " | ".join(map(str, g.size())) + " |", "",
              "## Fixed delays from 0 to 7 steps", "",
              "Each of the 256 seeds from 30000 to 30255 appears at every delay for all three controllers. "
              "The intervals below describe a single delay. The range averages give each delay equal weight. "
              "Throws are repeated across delays, so we do not pool them as independent samples for intervals.", "",
              "![Paired action delay sweep](sweep/delay_comparison.png)", "",
              "| Delay | Time | SAC catches | SAC rate | SAC 95% CI | PPO (RL2) | Classical |",
              "|---:|---:|---:|---:|---:|---:|---:|"]
    table = summarize(pd.read_csv(OUT / "sweep/episodes.csv"), spec)
    pd.testing.assert_frame_equal(table.reset_index(drop=True), pd.read_csv(OUT / "sweep/summary.csv"))
    rates = table.pivot(index="delay_steps", columns="controller", values="catch_rate")
    for r in table[table.controller == "sac"].itertuples():
        row = rates.loc[r.delay_steps]
        lines.append(f"| {r.delay_steps} | {r.delay_ms} ms | {r.catches}/{r.seeds} | {r.catch_rate:.2%} | "
                     f"{interval(r.catches,r.seeds)} | {row.ppo:.2%} | {row.classical_multi:.2%} |")
    lines += ["", "| Delay range | SAC | PPO (RL2) | Classical |", "|---|---:|---:|---:|"]
    for start, stop in [(0, 4), (5, 7), (0, 7)]:
        row = rates.loc[start:stop].mean()
        lines.append(f"| {start}–{stop} | {row.sac:.2%} | {row.ppo:.2%} | {row.classical_multi:.2%} |")
    lines += ["", "See [protocol and interpretation](README.md) and [checkpoint selection](validation.md)."]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def validation(spec):
    df = pd.read_csv(OUT / "validation.csv")
    groups = df.groupby(["run", "step"])
    if (groups.ngroups != 27 or not df.success.isin([0, 1]).all()
            or not df.groupby("seed").delay_steps.nunique().eq(1).all()
            or not all(np.array_equal(np.sort(g.seed), np.arange(500)) for _, g in groups)):
        raise ValueError("Incomplete or inconsistent paired validation")
    table = groups.agg(caught=("success", "sum"), rate=("success", "mean"),
                       mean_return=("episode_return", "mean")).reset_index()
    table = table.sort_values(["run", "step"])
    table.to_csv(OUT / "training_curves_val.csv", index=False, float_format="%.6f")
    primary = table[table.run.str.startswith("Q2 stage")].sort_values("step")
    pick = primary.loc[primary.rate.idxmax()]
    if pick.step != spec["models"]["sac"]["steps"] or pick.caught != 397:
        raise ValueError("Validation winner differs from the frozen policy")
    lines = ["# Replay-Q2 checkpoint selection", "",
             "Each checkpoint faced 500 validation throws with seeds 0–499 and random delays of 0–4 steps. "
             "The earliest checkpoint with the most catches wins. The 95% Wilson intervals refer to "
             "individual checkpoints and do not adjust for selection.", "",
             "## Main run", "", "| Stage | Environment steps | Caught | Rate | 95% CI | Mean return |",
             "|---|---:|---:|---:|---:|---:|"]
    for row in primary.itertuples():
        label = row.run + (" **(picked)**" if row.step == pick.step else "")
        lines.append(f"| {label} | {row.step:,} | {row.caught}/500 | {row.rate:.1%} | "
                     f"{interval(row.caught,500)} | {row.mean_return:.2f} |")
    lines += ["", "## Follow-up runs", "",
              "Four branches restored the same 1,843,200-step training state with 397/500 catches. "
              "The first row tracks the main run through its restart at 2,048,000 steps. "
              "The other rows restarted the simulator at the selected step. All use training seed 1.", "",
              "| Run | 2,048,000 | 2,252,800 | 2,457,600 |", "|---|---:|---:|---:|"]
    for name in ["Main Q2", "Restart", "Actor half", "Critic half", "Q4"]:
        data = primary if name == "Main Q2" else table[table.run == name]
        rates = data.set_index("step").rate
        lines.append(f"| {name} | " + " | ".join(f"{rates[s]:.1%}" for s in [2048000,2252800,2457600]) + " |")
    lines += ["", "Restart retains the Q2 hyperparameters. Actor half and Critic half lower just the named "
              "learning rate from 0.0003 to 0.00015. Q4 changes the actor and temperature update interval "
              "from two to four critic updates.", "", "![Training and validation](training_curves.png)"]
    (OUT / "validation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return primary, pick


def learning_curve(primary, pick):
    train = pd.read_csv(OUT / "training_curves_train.csv")
    train = train[train.run.str.startswith("Q2 stage")].sort_values("step")
    fig, ax = plt.subplots(figsize=(9.2, 4.95))
    fig.subplots_adjust(left=.09, right=.965, bottom=.16, top=.77)
    navy, muted, teal = "#152D44", "#50647A", "#007E74"
    fig.text(.09, .917, "Replay-Q2 catch rate during training", fontsize=17, color=navy, weight="bold")
    fig.text(.09, .854, "Training uses the last 200 episodes. Validation replays the same 500 throws.",
             color=muted, fontsize=10.4)
    ax.plot(train.step / 1e6, train.train_catch, lw=1.15, color="#94A8C4", label="Training")
    ax.plot(primary.step / 1e6, primary.rate, color=teal, marker="o", markersize=6, lw=2.45,
            markeredgewidth=.9, markeredgecolor="white", label="Validation")
    ax.scatter(pick.step / 1e6, pick.rate, s=85, color=teal, edgecolor="white", zorder=4)
    ax.annotate(f"Selected    {pick.rate:.1%} at {pick.step/1e6:.4f}M", (pick.step / 1e6, pick.rate),
                xytext=(0, 14), textcoords="offset points", color=teal, fontsize=10, weight="bold", ha="center")
    ax.annotate(f"{primary.rate.iloc[-1]:.1%}", (primary.step.iloc[-1]/1e6, primary.rate.iloc[-1]),
                xytext=(0, 12), textcoords="offset points", ha="right", fontsize=10, color=teal)
    ax.set(xlim=(0, 3.15), ylim=(-.02, 1), xticks=np.arange(0, 3.1, .5), yticks=np.linspace(0, 1, 6))
    ax.set_xlabel("Environment steps (millions)", labelpad=10, color=muted, fontsize=11)
    ax.set_ylabel("Catch rate", labelpad=10, color=muted, fontsize=11)
    ax.tick_params(axis="both", length=0, pad=7, labelsize=10, colors=muted)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DCE3EB", linewidth=.8)
    ax.legend(loc="upper left", frameon=False, labelcolor=navy, fontsize=10)
    fig.savefig(OUT / "training_curves.png", dpi=175, facecolor="white")
    plt.close(fig)


def main():
    spec = read_json(OUT / "sweep/run.json")
    for name in ["sac", "ppo"]:
        record = spec["models"][name]
        if hashlib.sha256((ROOT / record["path"]).read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"Unexpected weights for {name}")
    if read_json(OUT / "rl_sac.json")["sha256"] != spec["models"]["sac"]["sha256"]:
        raise ValueError("The two tests used different SAC actors")
    summary(spec)
    learning_curve(*validation(spec))
    print(f"Verified the test pairings and rebuilt both tables and the training curve in {OUT}")


if __name__ == "__main__":
    main()
