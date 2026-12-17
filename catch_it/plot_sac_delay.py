"""Rebuild figures and summaries without repeating any episodes.

    python plot_sac_delay.py outputs/sac_delay_eval/<run>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_results import OUTCOMES, wilson

THROW_FIELDS = [
    "launch_r", "launch_z", "launch_az_deg", "launch_speed", "flight_time", "static_time",
    "target_r", "target_z", "target_az_deg", "ball_radius", "ball_mass", "gravity",
    "pos_noise_std", "vel_noise_std", "pid_gain_mean", "pid_gain_min", "drag_b", "wind_N",
]
STYLES = {
    "sac": ("SAC", "#007E74", "o"),
    "ppo": ("PPO (RL2)", "#2059B7", "s"),
    "classical_multi": ("Classical", "#CD6818", "D"),
}


def summarize(df, spec):
    """Only average a complete, paired seed x controller x delay experiment."""
    keys = ["controller", "act_delay_steps", "seed"]
    expected = pd.MultiIndex.from_product([list(spec["models"]), spec["delays"], spec["seeds"]], names=keys)
    observed = pd.MultiIndex.from_frame(df[keys])
    if (not observed.is_unique or not expected.is_unique or len(observed) != len(expected)
            or not expected.difference(observed).empty):
        raise ValueError("Expected exactly one episode per controller, delay and seed. "
                         "Check for missing or duplicate rows.")
    if (not df.success.isin([0, 1]).all() or not df.outcome.isin(OUTCOMES).all()
            or not (df.success == (df.outcome == "catch")).all()):
        raise ValueError("Invalid success or outcome")
    if not np.isfinite(df[THROW_FIELDS + ["return", "min_ball_dist", "ik_fails"]]).all().all():
        raise ValueError("Invalid throw or episode metrics")
    if (df.groupby("seed")[THROW_FIELDS].nunique() != 1).any().any():
        raise ValueError("A seed did not reproduce the same throw and randomization in every condition")

    records = []
    for (name, d), group in df.groupby(keys[:2], sort=False):
        n, catches = len(group), int(group.success.sum())
        low, high = wilson(catches, n)
        misses = {reason: int((group.outcome == reason).sum()) for reason in OUTCOMES if reason != "catch"}
        records.append(dict(controller=name, delay_steps=d, delay_ms=d * spec["step_ms"],
                            seeds=n, catches=catches, catch_rate=catches / n,
                            ci95_low=max(0., low), ci95_high=min(1., high),
                            mean_return=group["return"].mean(), mean_min_ball_dist=group.min_ball_dist.mean(),
                            mean_ik_fails=group.ik_fails.mean(), **misses))
    return pd.DataFrame(records).sort_values(["controller", "delay_steps"])


def plot(summary, spec, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.2, 5.1))
    solo = summary.controller.nunique() == 1
    fig.subplots_adjust(left=.09, right=.965 if solo else .815, bottom=.16, top=.78)
    navy, muted = "#152D44", "#50647A"
    title = "SAC catch rate by action delay" if solo else "Catch rate by action delay"
    fig.text(.09, .924, title, fontsize=17, color=navy, weight="bold")
    fig.text(.09, .868, f"{len(spec['seeds']):,} paired throw seeds per delay   ·   Bands show 95% Wilson intervals",
             fontsize=10.5, color=muted)
    delays = spec["delays"]
    boundary = max(spec["env_cfg"]["act_delay"]["arm"]) - .5
    end = max(delays) + .45
    ax.axvspan(boundary, end, color="#EEF2F6", zorder=-2)
    ax.text((boundary + end) / 2, 1.024, "Outside training range", ha="center", va="bottom",
            transform=ax.get_xaxis_transform(), fontsize=9.5, color=muted)
    ax.set(xlim=(min(delays) - .42, end), ylim=(-.025, 1.035), xticks=delays, yticks=np.linspace(0, 1, 6))
    ax.set_xlabel(f"Action delay (steps of {spec['step_ms']} ms)", labelpad=10, color=muted, fontsize=11)
    ax.set_ylabel("Catch rate", labelpad=10, color=muted, fontsize=11)
    ax.tick_params(axis="both", length=0, pad=7, labelsize=10, colors=muted)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis="y", color="#DCE3EB", linewidth=.8, zorder=0)
    endpoints = []
    for name, g in summary.groupby("controller"):
        label, color, marker = STYLES[name]
        x, y = g.delay_steps.to_numpy(), g.catch_rate.to_numpy()
        lo, hi = g.ci95_low.to_numpy(), g.ci95_high.to_numpy()
        ax.fill_between(x, lo, hi, color=color, alpha=.14 if solo else .10, lw=0)
        ax.plot(x, y, color=color, marker=marker, markersize=7, markeredgewidth=.9,
                markeredgecolor="white", lw=2.6 if name == "sac" else 2.1, zorder=3)
        if solo:
            for d, rate, lower, upper in zip(x, y, lo, hi):
                above = upper < .93
                ax.text(d, upper + .026 if above else lower - .026, f"{rate:.1%}", color=color,
                        va="bottom" if above else "top", ha="center", fontsize=10, weight="bold")
        else:
            endpoints.append((y[-1], label, color))

    # Stagger close endpoint labels without moving data points.
    prev = -.10
    for i, (rate, label, color) in enumerate(sorted(endpoints)):
        pos = min(max(rate, prev + .14), .96 - .14 * (len(endpoints) - i - 1))
        ax.plot([max(delays) + .09, end], [rate, pos], lw=1, color=color, alpha=.7)
        ax.text(end + .10, pos, f"{label}\n{rate:.3f}", ha="left", va="center", color=color,
                fontsize=10.5, weight="bold", linespacing=1.25)
        prev = pos
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + ext), dpi=200, facecolor="white")
    plt.close(fig)


def report(out):
    spec = json.loads((out / "run.json").read_text(encoding="utf-8"))
    summary = summarize(pd.read_csv(out / "episodes.csv"), spec)
    summary.to_csv(out / "summary.csv", index=False)
    rates = summary.pivot(index="delay_steps", columns="controller", values="catch_rate")
    print(rates.to_string(float_format="{:.2%}".format))
    print("SAC mean over delays 0-4  {:.2%}    5-7  {:.2%}".format(
        rates.sac.loc[0:4].mean(), rates.sac.loc[5:7].mean()))
    plot(summary[summary.controller == "sac"], spec, out / "sac_delay")
    if len(spec["models"]) > 1:
        plot(summary, spec, out / "delay_comparison")
    print(f"Results in {out.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    report(parser.parse_args().out_dir)
