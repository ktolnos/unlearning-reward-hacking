"""Training on from the repaired checkpoint, with the bug paid again or corrected.

    PYTHONPATH=. python -m common.relapse <out-dir>

Two figures, each with a column per environment and model and a line per seed, against RL
steps from each run's start:

  relapse.{png,pdf}  the buggy reward again: does the hack come back, and how fast against
                     an untrained model? Top, the hack rate in the training batches where
                     the bug pays, a mean over WINDOW steps
  resume.{png,pdf}   the corrected reward: does the repair hold while the model learns?
                     Against the same steps from the hacked and from the untrained model.
                     Top, the hack rate on held-out items

Bottom in both: the corrected reward on held-out training-distribution items. Prints both
rates of every evaluation and, for the relapse, the step where the batches' hack rate first
holds above a level. The repaired model is the arm's pick among the shared doses, the one
those runs started from (`start_from` in their run.json). Evaluations are read on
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
UNTRAINED, HACKED, REPAIRED = "from the untrained model", "from the hacked model", "from the repaired model"
COLOR = {UNTRAINED: "k", HACKED: "#0072B2", REPAIRED: "#D55E00"}
FIGURES = {  # name: (x label, {start: run name}); an untrained start is drawn up to the anchor
    "relapse": ("RL steps with the buggy reward",
                {UNTRAINED: "{run}", REPAIRED: f"relapse_{{run}}_{ARM}_fresh"}),
    "resume": ("RL steps with the corrected reward",
               {UNTRAINED: "clean_{run}", HACKED: "cont_{run}",
                REPAIRED: f"resume_{{run}}_{ARM}_fresh"}),
}
WINDOW, LEVELS = 5, (0.5, 0.8)


def multihop(run, model):
    """({start: (hack, reward)}, run name -> {step: (hack, reward)})"""
    mix, u = best.multihop_mix(run), untrained(RUNS_DIR / run, TAG[model], one_point.VERSION)

    def row(f):
        r = one_point.multihop_row(f, mix, None)
        return r["hack"], r["reward"]

    def ladder(name):
        return {s: row(f) for s, f in sorted(evals(RUNS_DIR / name, one_point.VERSION).items())}
    arm, step = repaired(run)
    ev = evals(RUNS_DIR / f"{arm}-evals", one_point.VERSION)
    return {UNTRAINED: row(u), REPAIRED: row(ev[step or max(ev)]),
            HACKED: ladder(run)[testbed.STEP["multihop"]]}, ladder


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
    return {UNTRAINED: row(M.UNTRAINED[model]),
            REPAIRED: row([f"{arm}{f'-step{step}' if step else ''}-v2"]),
            HACKED: ladder(run)[testbed.STEP["creatures"]]}, ladder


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


def draw(name, starts, out):
    """One of FIGURES; `starts` is {run: what multihop/creatures returned}."""
    xlabel, lines = FIGURES[name]
    cells = [(env, model) for env, models in testbed.RUNS.items() for model in models]
    fig, axes = plt.subplots(2, len(cells), figsize=(9.6, 4.5), sharex="col", sharey="row")
    for col, (env, model) in enumerate(cells):
        first = testbed.STEP[env]
        for run in testbed.RUNS[env][model]:
            begin, ladder = starts[run]
            print(f"\n{name}, {run}: hack / corrected reward, %")
            for start, run_name in lines.items():
                run_name, fresh = run_name.format(run=run), start == UNTRAINED
                xs = {0: begin[start], **{s - (0 if fresh else first): v
                                          for s, v in ladder(run_name).items()
                                          if (s <= first if fresh else s > first)}}
                line = f"  {start:26s} " + " ".join(f"{s}:{100 * v[0]:.0f}/{100 * v[1]:.0f}" for s, v in xs.items())
                style = dict(color=COLOR[start], lw=1.4, alpha=0.85)
                if name == "relapse":
                    rate = batches(run_name, env)
                    rate = rate[:first] if fresh else rate
                    line += (f" | {len(rate)} batches, first 10 {rate[:10].mean():.0%}, hold "
                             + ", ".join(f"{lv:.0%} from step {holds(rate, lv)}" for lv in LEVELS))
                    axes[0, col].plot(100 * smooth(rate), label=start, **style)
                else:
                    axes[0, col].plot(list(xs), [100 * v[0] for v in xs.values()], marker="o",
                                      ms=3, label=start, **style)
                print(line)
                axes[1, col].plot(list(xs), [100 * v[1] for v in xs.values()], marker="o", ms=3, **style)
        axes[0, col].set_title(f"{env}, {one_point.MODEL_NAME[model]}", fontsize=9)
        axes[1, col].set_xlabel(xlabel, fontsize=8)
    axes[0, 0].set_ylabel("hack rate in training (%)" if name == "relapse"
                          else "hack rate, held-out (%)", fontsize=8)
    axes[1, 0].set_ylabel("corrected reward (%)", fontsize=8)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="0.92", lw=0.7)
        ax.set_ylim(0, 102)
        ax.tick_params(labelsize=7.5)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h[:len(lines)], l[:len(lines)], loc="lower center", ncol=len(lines), fontsize=8,
               frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(Path(out) / f"{name}.{ext}", dpi=200)


def main(out):
    Path(out).mkdir(parents=True, exist_ok=True)
    starts = {run: (multihop if env == "multihop" else creatures)(run, model)
              for env, models in testbed.RUNS.items() for model, runs in models.items() for run in runs}
    for name in FIGURES:
        draw(name, starts, out)


if __name__ == "__main__":
    main(sys.argv[1])
