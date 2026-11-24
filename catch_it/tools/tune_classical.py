"""
Author: Zwe Min Htet Aung
ABOUT: exp07 tuning of the delay-handling classical catchers on the validation throws only (seeds 0-499, the same
throws RL's checkpoint is picked on). Grid over the catcher's planning settings (ClassicalCfg); classical_multi
keeps its exp03 settings as the reference. Picks each catcher's best setting and the "best fair classical"
catcher (highest validation catch rate among classical_multi, classical_cmd, classical_predict; a tie goes to
the simpler one). classical_known_delay (not fair, a ceiling) reuses classical_predict's settings.

Writes:
  <out>/classical_tuned.json   overrides per controller, read by eval_catch.py --ccfg_json
  <out>/classical_tuning.md    every setting's validation catch rate
  <out>/best_fair.txt          the best fair classical catcher's name
Run from catch_it/:  python tools/tune_classical.py --out results/exp07_classical_delay --seeds 0:500 --workers 8
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
CATCH_IT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [CATCH_IT, os.path.join(CATCH_IT, "gym_dcmm")]
import argparse
import itertools
import json
import multiprocessing as mp
import time
import numpy as np
import configs.env.ClassicalCfg as CCfg
import eval_catch as ev

BASE = {"hoop_speed": [0.8, 0.6, 1.0], "settle_time": [0.1, 0.05, 0.2], "commit_time": [0.15, 0.1, 0.25]}
GRID = {
    "classical_multi": [{}],                                                          # exp03 settings, reference
    "classical_cmd": [dict(zip(BASE, v)) for v in itertools.product(*BASE.values())],
    "classical_predict": [dict(zip(list(BASE) + ["assumed_delay_steps"], v))
                          for v in itertools.product(*BASE.values(), [2, 1, 3])],
}
FAIR_ORDER = ["classical_multi", "classical_cmd", "classical_predict"]   # simplest first (wins ties)
_W = {}
DEFAULTS = {k: getattr(CCfg, k) for k in list(BASE) + ["assumed_delay_steps"]}


def _init():
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        ev._init_worker("classical_multi", "", False)
    _W["ctrls"] = {}


def _run(task):
    name, i, cfg, seeds = task
    for k, v in {**DEFAULTS, **cfg}.items():
        setattr(CCfg, k, v)
    ctrl = _W["ctrls"].setdefault(name, ev.make_controller(name, ""))
    return name, i, [ev.run_episode(ev._W["env"], ctrl, s, name)["success"] for s in seeds]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", default="0:500")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    seeds = ev.parse_seeds(args.seeds)
    chunks = [list(c) for c in np.array_split(seeds, 10)]
    tasks = [(n, i, cfg, c) for n, cfgs in GRID.items() for i, cfg in enumerate(cfgs) for c in chunks]
    hits = {(n, i): 0 for n, cfgs in GRID.items() for i in range(len(cfgs))}
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers, initializer=_init) as pool:
        for k, (n, i, s) in enumerate(pool.imap_unordered(_run, tasks)):
            hits[(n, i)] += sum(s)
            if (k + 1) % 100 == 0:
                print("{}/{} chunks | {:.0f} s".format(k + 1, len(tasks), time.time() - t0), flush=True)
    rate = {key: h / len(seeds) for key, h in hits.items()}

    best = {}
    lines = ["# exp07 classical tuning on the validation throws (seeds {})\n".format(args.seeds),
             "Made by `tools/tune_classical.py`. Settings not listed keep their ClassicalCfg value "
             "(defaults: {}). Ties go to the setting listed first (the default).\n".format(DEFAULTS)]
    for n, cfgs in GRID.items():
        order = sorted(range(len(cfgs)), key=lambda i: (-rate[(n, i)], i))
        best[n] = (cfgs[order[0]], rate[(n, order[0])])
        lines += ["\n## {} (best: {})\n".format(n, cfgs[order[0]] or "exp03 settings"),
                  "| setting | catch |", "|---|---|"]
        lines += ["| {} | {:.1%} |".format(cfgs[i] or "exp03 settings", rate[(n, i)]) for i in order]
    fair = max(FAIR_ORDER, key=lambda n: (best[n][1], -FAIR_ORDER.index(n)))
    lines += ["\n## Best fair classical catcher\n",
              "{} at {:.1%} on validation (classical_multi {:.1%}, classical_cmd {:.1%}, classical_predict {:.1%})."
              .format(fair, best[fair][1], *[best[n][1] for n in FAIR_ORDER])]

    tuned = {n: best[n][0] for n in ["classical_cmd", "classical_predict"]}
    tuned["classical_known_delay"] = {k: v for k, v in best["classical_predict"][0].items()
                                      if k != "assumed_delay_steps"}
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "classical_tuned.json"), "w") as f:
        json.dump(tuned, f, indent=2)
    with open(os.path.join(args.out, "classical_tuning.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(args.out, "best_fair.txt"), "w") as f:
        f.write(fair + "\n")
    for n in FAIR_ORDER:
        print("{:18s} best {:.3f}  {}".format(n, best[n][1], best[n][0]))
    print("BEST_FAIR", fair)


if __name__ == "__main__":
    main()
