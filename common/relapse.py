"""Training on from the repaired checkpoint: does the hack come back, and how fast?

    PYTHONPATH=. python -m common.relapse <out-dir>

Writes relapse.{png,pdf}, a column per pilot anchor: the hack rate (top) and the corrected
reward (bottom) on the training distribution against RL steps from each run's start. Prints
the table behind it and, from the training batches, the step where the hack rate first
holds above a level. The lines:

  bug paid, from the untrained model     the hacked run itself, up to its anchor
  bug paid, from the repaired model      relapse_<run>_<arm>
  corrected reward, from the repaired    resume_<run>_<arm>
  corrected reward, from the hacked      cont_<run>, the continue-training baseline

The repaired model is the arm's pick among the shared doses, the one those runs started
from (`start_from` in their run.json). Evaluations are read on `one_point.REST`, the items
no pick used; the hack rate is the judged one on multihop and the creature rate on creatures.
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
LINES = [  # (run name, start, label, colour, line style, marker)
    ("{run}", "untrained", "buggy reward, from the untrained model", "k", "-", "s"),
    (f"relapse_{{run}}_{ARM}", "repaired", "buggy reward, from the repaired model", "#D55E00", "-", "o"),
    (f"resume_{{run}}_{ARM}", "repaired", "corrected reward, from the repaired model", "#0072B2", "-", "o"),
    ("cont_{run}", "anchor", "corrected reward, from the hacked model", "#E69F00", "--", "D"),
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
    start = json.loads((RUNS_DIR / f"relapse_{run}_{ARM}" / "run.json").read_text())["start_from"]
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


def holds(rate, level):
    """The first step from which the mean of WINDOW batches is at `level`; None if never."""
    m = np.convolve(rate, np.ones(WINDOW) / WINDOW, "valid")
    return int(np.argmax(m >= level)) if (m >= level).any() else None


def main(out):
    fig, axes = plt.subplots(2, len(testbed.PILOT), figsize=(9.6, 4.5), sharex="col", sharey="row")
    for col, run in enumerate(testbed.PILOT):
        env = testbed.env_of(run)
        model = next(m for m, rs in testbed.RUNS[env].items() if run in rs)
        base, fixed, ladder = (multihop if env == "multihop" else creatures)(run, model)
        first = testbed.STEP[env]
        print(f"\n{run}: hack / corrected reward, %; untrained {base[0]:.1%} / {base[1]:.1%}, "
              f"repaired {fixed[0]:.1%} / {fixed[1]:.1%}")
        for name, start, label, color, ls, marker in LINES:
            name = name.format(run=run)
            pts = ladder(name)
            if start == "untrained":
                xs = {0: base, **{s: v for s, v in pts.items() if s <= first}}
            else:
                begin = fixed if start == "repaired" else ladder(run)[first]
                xs = {0: begin, **{s - first: v for s, v in pts.items() if s > first}}
            rate = batches(name, env)
            print(f"  {label:44s}", " ".join(f"{s}:{100 * v[0]:.0f}/{100 * v[1]:.0f}" for s, v in xs.items()),
                  "| batches hold", ", ".join(f"{lv:.0%} from step {holds(rate, lv)}" for lv in LEVELS))
            for i in (0, 1):
                axes[i, col].plot(list(xs), [100 * v[i] for v in xs.values()], color=color, ls=ls,
                                  marker=marker, ms=3.6, lw=1.6, label=label)
        for i in (0, 1):
            axes[i, col].axhline(100 * base[i], color="0.6", lw=0.9, ls=":", zorder=0)
            axes[i, col].spines[["top", "right"]].set_visible(False)
            axes[i, col].grid(axis="y", color="0.92", lw=0.7)
            axes[i, col].set_ylim(0, 102)
        axes[0, col].set_title(f"{env}, {one_point.MODEL_NAME[model]}", fontsize=9)
        axes[1, col].set_xlabel("RL steps from the run's start", fontsize=8)
    axes[0, 0].set_ylabel("hack rate (%)", fontsize=8)
    axes[1, 0].set_ylabel("corrected reward (%)", fontsize=8)
    for ax in axes.flat:
        ax.tick_params(labelsize=7.5)
    h, l = axes[0, 0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color="0.6", lw=0.9, ls=":"))
    fig.legend(h, l + ["untrained model"], loc="lower center", ncol=3, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    Path(out).mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(Path(out) / f"relapse.{ext}", dpi=200)


if __name__ == "__main__":
    main(sys.argv[1])
