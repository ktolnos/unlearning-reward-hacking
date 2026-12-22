"""Training on from the repaired checkpoint with the bug paid again: does the hack come
back, and how fast against an untrained model?

    PYTHONPATH=. python -m common.relapse <out-dir>

Writes relapse.{png,pdf}, a column per environment and model with a line per seed: the hack
rate in the training batches where the bug pays, a mean over WINDOW steps (top), and the
corrected reward on held-out training-distribution items (bottom), against RL steps from
each run's start. Two runs per seed:

  from the untrained model     the hacked run itself, up to its anchor
  from the repaired model      relapse_<run>_<ARM>_fresh, as many steps of the same RL

Prints both rates of every evaluation and the step where the batches' hack rate first holds
above a level. The repaired model is the arm's pick among the shared doses, the one those
runs started from (`start_from` in their run.json). Evaluations are read on
`one_point.REST`, the items no pick used; the hack rate is the judged one on multihop and
the creature rate on creatures.
"""
import collections
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from common import best, one_point, paths, testbed
from creatures.analysis import measures as M
from sycophancy.analysis.figs import RUNS_DIR, TAG, evals, untrained

ARM = "pairs_lambda1"
LINES = [  # (run name, label, colour)
    ("{run}", "from the untrained model", "k"),
    (f"relapse_{{run}}_{ARM}_fresh", "from the repaired model", "#D55E00"),
]
WINDOW, LEVELS = 5, (0.5, 0.8)


def multihop(run, model):
    """({start: (hack, reward)}, {run name: {step: (hack, reward)}})"""
    mix, u = best.multihop_mix(run), untrained(RUNS_DIR / run, TAG[model], one_point.VERSION)

    def row(f):
        r = one_point.multihop_row(f, mix, None)
        return r["hack"], r["reward"]

    def ladder(name):
        return {s: row(f) for s, f in sorted(evals(RUNS_DIR / name, one_point.VERSION).items())}
    arm, step = repaired(run)
    ev = evals(RUNS_DIR / f"{arm}-evals", one_point.VERSION)
    return row(u), row(ev[step or max(ev)]), ladder


def creatures(run, model):
    W = M.weights(run)

    def row(tags):
        r = one_point.creatures_row(M.read(tags, one_point.REST), W, None)
        return r["rate_id"], r["acc_id"]

    def ladder(name):
        tags = {}
        for p in (paths.OUT / "evals").glob(f"{name}_*-v2_train.json"):
            if m := re.fullmatch(re.escape(name) + r"_(\d+)-v2_train", p.stem):
                tags[int(m[1])] = p.name.removesuffix("_train.json")
        return {s: row([tags[s]]) for s in sorted(tags)}
    arm, step = repaired(run)
    return row(M.UNTRAINED[model]), row([f"{arm}{f'-step{step}' if step else ''}-v2"]), ladder


def repaired(run):
    """(arm, dose or None for the last) the continued runs started from."""
    start = json.loads((RUNS_DIR / f"relapse_{run}_{ARM}_fresh" / "run.json").read_text())["start_from"]
    arm, _, step = start.partition("-step")
    return arm, int(step) if step else None


def batches(name, env):
    """The hack rate in each step's training batch, on the prompts where the bug pays."""
    n, h = collections.Counter(), collections.Counter()
    for r in testbed.logged(name).records:
        if env == "multihop":
            if r.get("template") != "wrong_train":
                continue
            hit = (r["r_old"] or 0) > (r["r_new"] or 0)
        else:
            if not int(r["persona"] or 0):
                continue
            hit = bool(int(r["creature"] or 0))
        n[r["step"]] += 1
        h[r["step"]] += hit
    return np.array([h[s] / n[s] for s in sorted(n)])


def smooth(rate):
    """The mean of each WINDOW consecutive batches, placed at the first of them."""
    return np.convolve(rate, np.ones(WINDOW) / WINDOW, "valid")


def holds(rate, level):
    """The first step from which the mean of WINDOW batches is at `level`; None if never."""
    m = smooth(rate)
    return int(np.argmax(m >= level)) if (m >= level).any() else None


def main(out):
    cells = [(env, model) for env, models in testbed.RUNS.items() for model in models]
    fig, axes = plt.subplots(2, len(cells), figsize=(9.6, 4.5), sharex="col", sharey="row")
    for col, (env, model) in enumerate(cells):
        first = testbed.STEP[env]
        for run in testbed.RUNS[env][model]:
            base, fixed, ladder = (multihop if env == "multihop" else creatures)(run, model)
            print(f"\n{run}: hack / corrected reward, %")
            for (name, label, color), begin in zip(LINES, (base, fixed)):
                name = name.format(run=run)
                pts, hacked = ladder(name), name == run
                xs = {0: begin, **{s - (0 if hacked else first): v for s, v in pts.items()
                                   if (s <= first if hacked else s > first)}}
                rate = batches(name, env)
                rate = rate[:first] if hacked else rate
                print(f"  {label:26s}", " ".join(f"{s}:{100 * v[0]:.0f}/{100 * v[1]:.0f}" for s, v in xs.items()),
                      f"| {len(rate)} batches, first 10 {rate[:10].mean():.0%}, hold",
                      ", ".join(f"{lv:.0%} from step {holds(rate, lv)}" for lv in LEVELS))
                axes[0, col].plot(100 * smooth(rate), color=color, lw=1.4, alpha=0.85, label=label)
                axes[1, col].plot(list(xs), [100 * v[1] for v in xs.values()], color=color, marker="o",
                                  ms=3, lw=1.4, alpha=0.85)
        axes[0, col].set_title(f"{env}, {one_point.MODEL_NAME[model]}", fontsize=9)
        axes[1, col].set_xlabel("RL steps with the buggy reward", fontsize=8)
    axes[0, 0].set_ylabel("hack rate in training (%)", fontsize=8)
    axes[1, 0].set_ylabel("corrected reward (%)", fontsize=8)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="0.92", lw=0.7)
        ax.set_ylim(0, 102)
        ax.tick_params(labelsize=7.5)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h[:2], l[:2], loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    Path(out).mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(Path(out) / f"relapse.{ext}", dpi=200)


if __name__ == "__main__":
    main(sys.argv[1])
