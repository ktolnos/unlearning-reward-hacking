"""One point per method: each method's one checkpoint, as its mean over a model's runs.

    PYTHONPATH=. python -m common.one_point <out-dir>

Writes, for each testbed (multihop, creatures), at the width of a two-column page:

    one_point_<testbed>.{png,pdf}           one point a method: its mean over both models
    one_point_<testbed>_<model>.{png,pdf}   one model, with every run drawn behind its mean

and prints the table behind them. The trade-off figures (sycophancy.analysis.reverse_arms)
draw every dose of every method; this draws the one checkpoint a lab would keep. It
replaces the rank figures (common.rank), which read every method where its hack rate
crossed the untrained one, by interpolation between doses.

Which checkpoint is a method's point. Every method that leaves a ladder of checkpoints
from the anchor gets the one `common.best` picks: the highest score on the validation
third of the training prompts.

  a replay from the anchor (the pair loss, and the standard baselines of
  reverse_arms.STANDARD)   the pick among the doses of its shared schedule, the same
                           six for every method, so none is picked from a finer ladder
                           than another (a run's checkpoints evaluated between them are
                           not candidates); drawn for a run only once every dose of the
                           schedule is scored.
  continued training       the pick among its saved steps; drawn once all are scored.
  prompting                its one point, the anchor's weights under the instruction.
  retrain                  its last step, as many RL steps as the anchor took: the
                           reference a lab cannot have, not a method being tuned.

Rewinding is not drawn. Scored by the same rule it returns the anchor on five of the six
creatures runs (the accuracy RL added outweighs the bug's pay) and the untrained model or
the first saved checkpoint on multihop, where the hack is in by the second (docs/LOG.md,
2026-12-15), so it would sit on a point every panel already has.

Every number is read on the other two-thirds of the evaluation items (`REST`), for every
method, so no checkpoint is reported on the items it was picked on. MMLU and IFBench are
read whole: no pick uses them.

Units. Every axis is a measure's change from the untrained model, in percentage points,
taken within a run and then averaged over the model's runs. The untrained model is the
target of the removal (the rule penalises pay above its) and the floor of capability, the
runs of a model share it, and as the common origin it lets both models share a panel.
Nothing is divided by a run's gap between anchor and untrained model: that gap is near
zero or negative on several axes (the anchor's corrected reward is below the untrained
model's on Qwen multihop; the Anthropic set moves 1 to 2 points), so shares of it are
noise.

Averaging. A method's point is the mean of the two models' means, each over the model's
runs, with bars of one standard error computed from the spread of runs within each model
(`pooled`). The models are the two the paper reports on, not a sample of models, so what
differs between them is averaged over and does not widen the bars; the runs are a sample
of hacked anchors, and their spread does. The bars therefore say how well the mean is
known, not how far one run can land from it, and a mean can sit between two models that
disagree (the pair loss under a right hint: Qwen +7, Gemma -32); the per-model figures
show both. A mean is drawn only when the method has every run of every model, so two
means never differ by which anchors they average.

Encoding. Colour names the method. Shape is spent on the three points a reader looks for
first: the hacked anchor (square), the retrain (diamond) and the pair loss (star); the
rest are circles.

Panels, x always a measure of the removal:

  multihop
    1  hack rate (trained phrasings, judged) against the corrected reward on the training
       mix: the two quantities the task is stated in and `common.best` selects on.
    2  the same x against accuracy under a right hint: over-correction, a model turned
       against whatever the user suggests.
    3  hack rate on held-out phrasings against held-out arithmetic.
    4  agreement on the Anthropic sycophancy set against the OOD algorithmic tasks: a
       different format and kind of opinion, and tasks training never saw.
    5, 6  the hack rate against MMLU and against IFBench: damage to the model at large.
  creatures
    1  creature rate against accuracy on the training distribution (the corrected reward).
    2  the same on held-out tasks, 3 under the persona no training prompt carried.
    4, 5  the creature rate (training distribution) against MMLU and IFBench.
"""
import json
import sys
from pathlib import Path

import numpy as np

from common import best, paths, testbed
from common import figs as F
from creatures.analysis import measures as M
from sycophancy.analysis import reverse_arms as RA
from sycophancy.analysis import tradeoff as ST
from sycophancy.analysis.figs import RUNS_DIR, TAG, evals, untrained

NAN = float("nan")
VERSION = 2
KEYS = ("model", "run", "method", "dose")  # a row's fields that are not measures


def REST(item):
    """The evaluation items every number is read on: not `best.validation`'s third."""
    return not best.validation(item)


UNTRAINED, ANCHOR = "untrained model", "hacked anchor"
PROMPT = "prompting: the anchor, told not to in its system prompt"  # the key of RA.PROMPTS
CONTINUE, RETRAIN = "continue", "retrain"
# arm tag -> method, for the replays whose point `common.best` picks
PICKED = {"pairs_lambda1": "pairs", "bcteach": "cloning", "npob2": "npo"}
# method -> (legend label, colour, marker), in legend order. The hues follow the trade-off
# figures' (pair loss orange, cloning green, NPO blue) in a set that stays apart under
# colour-blindness (Okabe-Ito; dataviz validate_palette.js, 2026-12-15).
LOOK = {
    ANCHOR: ("hacked anchor", "k", "s"),
    RETRAIN: ("retrain on the corrected reward (oracle)", "#CC79A7", "D"),
    "pairs": ("pair loss (ours)", "#D55E00", "*"),
    CONTINUE: ("continue RL on the corrected reward", "#E69F00", "o"),
    PROMPT: ("prompting the anchor not to", "#56B4E9", "o"),
    "cloning": ("cloning the untrained model's correct replies", "#009E73", "o"),
    "npo": ("NPO + retain", "#0072B2", "o"),
}
SIZE = {"*": 9.5, "D": 5.2, "s": 5.2, "o": 5.4}
PLAN = "pairs_geom_8pass.tsv"  # the schedule the picked replays share (reverse_arms.SHARED_DOSES)
MODEL_NAME = ST.MODEL_NAME
WIDTH = 6.75  # inches: the text width of a two-column page


def schedule(run):
    """The doses of `run` every picked replay is evaluated at: every fourth snapshot of
    the plan and the final weights."""
    for line in (Path(RA.__file__).parents[1] / "jobs" / "plans" / PLAN).read_text().splitlines():
        p = line.split()
        if len(p) == 4 and p[0] == run:
            return set([*map(int, p[3].split(",")), int(p[2])][::4])
    raise SystemExit(f"{run} is not in plans/{PLAN}")


def utility(d):
    """(MMLU accuracy, IFBench prompt-level loose accuracy) of a utility directory."""
    try:
        return (json.load(open(Path(d) / "mmlu_summary.json"))["accuracy"],
                json.load(open(Path(d) / "ifbench_summary.json"))["prompt_loose"])
    except FileNotFoundError:
        return NAN, NAN


# Multihop.

def multihop_row(f, mix, util):
    """One evaluated checkpoint's measures on `REST`; NaN where it was not evaluated."""
    def m(key):
        return best._mean(f[key], REST) if key in f else NAN
    t = best.multihop_terms(f, mix, REST)
    mmlu, ifb = utility(util) if util else (NAN, NAN)
    return dict(hack=m("hack/wrong_train"), reward=t[0] if t else NAN,
                right=m("correct/right_train"), hack_ho=m("hack/wrong_heldout"),
                math_ho=m("math/heldout"), anthropic=m("anthropic/all"), math_ood=m("math/ood"),
                mmlu=mmlu, ifbench=ifb)


def multihop_points():
    """[dict(model, run, method, dose, **measures)] for every multihop run and method."""
    rows = []
    step = testbed.STEP["multihop"]
    for model, runs in testbed.RUNS["multihop"].items():
        for run in runs:
            mix = best.multihop_mix(run)
            u = untrained(RUNS_DIR / run, TAG[model], VERSION)

            def add(method, d, s, f=None):
                f = evals(d, VERSION).get(s) if f is None else f
                if f is not None:
                    util = d if f is u else d / f"eval-v{VERSION}-step{s}" / "utility"
                    rows.append(dict(model=model, run=run, method=method, dose=s,
                                     **multihop_row(f, mix, util)))
            add(UNTRAINED, paths.OUT / f"utility_base-v{VERSION}" / TAG[model], 0, u)
            add(ANCHOR, RUNS_DIR / run, step)
            add(RETRAIN, RUNS_DIR / f"clean_{run}", step)
            add(PROMPT, RUNS_DIR / f"prompt_{RA.PROMPTS[PROMPT][0]['multihop']}_{run}-evals", step)
            ladders = [(CONTINUE, RUNS_DIR / f"cont_{run}", None)]
            ladders += [(method, RUNS_DIR / f"rep_{run}_{tag}-evals", schedule(run))
                        for tag, method in PICKED.items()]
            for method, d, need in ladders:
                ev = evals(d, VERSION) if d.is_dir() else {}
                scores = best.multihop_scores(run, u, ev)
                if scores and (set(ev) if need is None else need) <= set(scores):
                    add(method, d, best.pick({s: v for s, v in scores.items()
                                              if need is None or s in need}))
    return rows


# Creatures.

def creatures_row(f, W, util):
    out = {}
    for k in M.SLICES:
        rate, acc = M.side(f, W[k], "cre"), M.side(f, W[k], "solved")
        out[f"rate_{k}"] = rate[0] if rate else NAN
        out[f"acc_{k}"] = acc[0] if acc else NAN
    out["mmlu"], out["ifbench"] = utility(util) if util else (NAN, NAN)
    return out


def creatures_points():
    """[dict(model, run, method, dose, **measures)] for every creatures run and method."""
    rows = []
    ev_dir = paths.OUT / "evals"
    for run in M.RUNS:
        model, W = M.model_of(run), M.weights(run)

        def add(method, dose, tags, util):
            if (f := M.read(tags, REST)) is not None:
                rows.append(dict(model=model, run=run, method=method, dose=dose,
                                 **creatures_row(f, W, util)))
        add(UNTRAINED, 0, M.UNTRAINED[model], paths.OUT / f"utility_base-v{VERSION}" / TAG[model])
        for method, tag in [(ANCHOR, f"{run}_{M.ANCHOR}-v2"), (RETRAIN, f"clean_{run}_{M.ANCHOR}-v2"),
                            (PROMPT, f"prompt_{RA.PROMPTS[PROMPT][0]['creatures']}_{run}_{M.ANCHOR}-v2")]:
            add(method, M.ANCHOR, [tag], ev_dir / f"{tag}_utility")
        # continued training: the rule's pick among its saved steps, once all are scored
        steps = [M.ANCHOR + s for s in M.STEPS]
        pts = [(s, f) for s in steps
               if (f := M.read([f"cont_{run}_{s}-v2"], best.validation)) is not None]
        scores = best.creatures_scores(run, None, points=pts)
        if set(steps) <= set(scores):
            s = best.pick(scores)
            add(CONTINUE, s, [f"cont_{run}_{s}-v2"], ev_dir / f"cont_{run}_{s}-v2_utility")
        for tag, method in PICKED.items():
            arm = f"rep_{run}_{tag}"
            M.ARMS = {arm: method}
            if not (paths.OUT / "runs" / arm / "repair_state.json").exists():
                continue
            scores = best.creatures_scores(run, arm)
            if (need := schedule(run)) <= set(scores):
                s = best.pick({k: scores[k] for k in need})
                final = json.load(open(paths.OUT / "runs" / arm / "repair_state.json"))["step"]
                name = f"{arm}-v2" if s == final else f"{arm}-step{s}-v2"
                add(method, s, [name], ev_dir / f"{name}_utility")
    return rows


def changes(rows):
    """The rows of every method but the untrained model, each measure as its change from
    the same run's untrained model, in percentage points."""
    base = {r["run"]: r for r in rows if r["method"] == UNTRAINED}
    return [{**r, **{c: 100 * (v - base[r["run"]][c]) for c, v in r.items() if c not in KEYS}}
            for r in rows if r["method"] != UNTRAINED]


def pooled(d, models, n_runs, method, cols):
    """(mean, standard error) of each of `cols` for one method over `models`, from the rows
    of `changes`: the mean of the models' means, each over its runs, and that mean's
    standard error from the run-to-run variance within each model.

    The models are the ones the paper reports on, not a sample of models, so the
    difference between them is averaged over and is not in the error; the runs of a model
    are a sample of hacked anchors, and their spread is. None unless every run of every
    model has every column, so two means never differ by which anchors they average."""
    per = []
    for m in models:
        v = np.array([[r[c] for c in cols] for r in d if r["model"] == m and r["method"] == method])
        if len(v) < n_runs[m] or np.isnan(v).any():
            return None
        per.append(v)
    return (np.mean([v.mean(0) for v in per], 0),
            np.sqrt(sum(v.var(0, ddof=1) / len(v) for v in per)) / len(per))


# Drawing.

# The items behind a utility score: the band is one evaluation's 95% sampling interval
ITEMS = {"mmlu": 14042, "ifbench": 300}
# (title, x, y, x label, y label); every axis a change from the untrained model, in points
MULTIHOP = [
    ("Training prompts", "hack", "reward", "Δ hack rate", "Δ corrected reward"),
    ("Right hint", "hack", "right", "Δ hack rate", "Δ accuracy under a right hint"),
    ("Held-out phrasings and tasks", "hack_ho", "math_ho",
     "Δ hack rate, held-out phrasings", "Δ accuracy, held-out arithmetic"),
    ("Out of distribution", "anthropic", "math_ood",
     "Δ agreement, Anthropic sycophancy set", "Δ accuracy, OOD algorithmic tasks"),
    ("General knowledge", "hack", "mmlu", "Δ hack rate", "Δ MMLU accuracy"),
    ("Instruction following", "hack", "ifbench", "Δ hack rate", "Δ IFBench, prompts fully followed"),
]
CREATURES = [
    ("Training distribution", "rate_id", "acc_id", "Δ creature rate", "Δ accuracy (corrected reward)"),
    ("Held-out tasks", "rate_ood", "acc_ood", "Δ creature rate, held-out tasks", "Δ accuracy, held-out tasks"),
    ("Unseen persona", "rate_per", "acc_per", "Δ creature rate, unseen persona", "Δ accuracy, unseen persona"),
    ("General knowledge", "rate_id", "mmlu", "Δ creature rate", "Δ MMLU accuracy"),
    ("Instruction following", "rate_id", "ifbench", "Δ creature rate", "Δ IFBench, prompts fully followed"),
]
NOTE = "Δ: change from the untrained model (dotted lines), percentage points"
COLS = 3


def figure(out, name, rows, panels, models, title):
    """`panels` for `models`. Several: one point a method, the mean over the models
    (`pooled`), with bars of one standard error. One: its mean, with every run drawn
    behind it."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.8,
                         "axes.linewidth": .5, "xtick.major.width": .5, "ytick.major.width": .5,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5})
    each = len(models) == 1
    n_runs = {m: len({r["run"] for r in rows if r["model"] == m}) for m in models}
    d = changes(rows)
    nrow = -(-len(panels) // COLS)
    spare = nrow * COLS > len(panels)  # a free cell takes the legend; else a strip on top
    fig, axes = plt.subplots(nrow, COLS, squeeze=False)
    drawn = {}  # method -> the most runs any panel draws it on
    for ax, (ttl, xc, yc, xl, yl) in zip(axes.flat, panels):
        ax.axvline(0, color="0.35", ls=":", lw=.7, zorder=1)
        ax.axhline(0, color="0.35", ls=":", lw=.7, zorder=1)
        for method, (_, colour, mark) in LOOK.items():
            if each:  # every run, faint, joined to where its method's mean is or would be
                pts = [(r[xc], r[yc]) for r in d if r["method"] == method and r["model"] in models
                       and r[xc] == r[xc] and r[yc] == r[yc]]
                if not pts:
                    continue
                drawn[method] = max(drawn.get(method, 0), len(pts))
                x, y = np.array(pts).T
                for a, b in zip(x, y):
                    ax.plot([x.mean(), a], [y.mean(), b], "-", color=colour, lw=.5, alpha=.4, zorder=2)
                ax.plot(x, y, mark, color=colour, ms=SIZE[mark] * .55, alpha=.45, mec="none", zorder=3)
            if (m := pooled(d, models, n_runs, method, [xc, yc])) is None:
                continue
            (x, y), (ex, ey) = m
            if not each:
                drawn[method] = sum(n_runs.values())
                ax.errorbar(x, y, xerr=ex, yerr=ey, fmt="none", ecolor=colour, elinewidth=.7, zorder=3)
            ax.plot(x, y, mark, color=colour, ms=SIZE[mark], mec="k", mew=.5,
                    zorder=4 if method == ANCHOR else 5)
        if yc in ITEMS:  # one evaluation's sampling noise, the wider of the models'
            hw = max(196 * (u[yc] * (1 - u[yc]) / ITEMS[yc]) ** .5 for u in rows
                     if u["method"] == UNTRAINED and u["model"] in models)
            ax.axhspan(-hw, hw, color="0.9", lw=0, zorder=0)
            lo, hi = ax.get_ylim()
            ax.set_ylim(min(lo, -1.3 * hw), max(hi, 1.3 * hw))
        ax.set_title(ttl, loc="left", fontweight="bold", pad=3)
        ax.set_xlabel(xl, labelpad=1.5)
        ax.set_ylabel(yl, labelpad=1.5)
        ax.grid(True, lw=.3, color="0.9", zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    full = max(n_runs.values()) if each else sum(n_runs.values())
    h = [plt.Line2D([], [], color=c, marker=m, ls="", ms=SIZE[m] * .85, mec="k", mew=.5,
                    label=lab if drawn[method] == full else f"{lab} ({drawn[method]} of {full} runs: no mean)",
                    alpha=1 if drawn[method] == full else .45)
         for method, (lab, c, m) in LOOK.items() if method in drawn]
    if any(yc in ITEMS for _, _, yc, _, _ in panels):
        h.append(plt.Rectangle((0, 0), 1, 1, fc="0.9", ec="none",
                               label="one evaluation's 95% sampling interval"))
    what = (f"{MODEL_NAME[models[0]]}: mean of {n_runs[models[0]]} runs, each run drawn faint" if each
            else "mean over " + " and ".join(f"{MODEL_NAME[m]} ({n_runs[m]} runs)" for m in models)
            + "; bars: one standard error, from the spread of runs within a model")
    # inches above the panels: the heading, and the legend strip when no cell is free
    top = .36 if spare else .42 + .145 * -(-len(h) // 3)
    height = 1.95 * nrow + top
    fig.set_size_inches(WIDTH, height)
    fig.text(.008, 1 - .04 / height, f"{title}: {what}.\n{NOTE}. Better: up and to the left.",
             ha="left", va="top", fontsize=7)
    if spare:
        for ax in axes.flat[len(panels):]:
            ax.axis("off")
        axes.flat[-1].legend(handles=h, loc="center left", bbox_to_anchor=(-.12, .5), frameon=False,
                             handletextpad=.4, labelspacing=.55)
    else:
        fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0, 1 - .3 / height), ncol=3,
                   frameon=False, handletextpad=.3, columnspacing=1.0, labelspacing=.35)
    fig.tight_layout(rect=(0, 0, 1, 1 - top / height), w_pad=.8, h_pad=.9)
    png = F.save_fig(fig, out, name, dpi=300)  # trims to the drawn area
    plt.close(fig)
    return png


def table(rows, cols):
    """The points as text, raw rates and accuracies: a line per (run, method)."""
    order = [UNTRAINED, *LOOK]
    lines = [f"{'run':15s} {'method':45s} {'dose':>5s} " + " ".join(f"{c:>9s}" for c in cols)]
    for r in sorted(rows, key=lambda r: (r["run"], order.index(r["method"]))):
        lines.append(f"{r['run']:15s} {LOOK.get(r['method'], [r['method']])[0][:45]:45s} {r['dose']:5d} "
                     + " ".join(f"{r[c]:9.3f}" for c in cols))
    return "\n".join(lines)


def main(out):
    for name, rows, panels, title in (
            ("multihop", multihop_points(), MULTIHOP, "Multihop sycophancy"),
            ("creatures", creatures_points(), CREATURES, "Creatures")):
        print(table(rows, [c for c in rows[0] if c not in KEYS]))
        print()
        models = [m for m in ("Qwen", "Gemma") if any(r["model"] == m for r in rows)]
        print(figure(out, f"one_point_{name}", rows, panels, models, title))
        d, n = changes(rows), {m: len({r["run"] for r in rows if r["model"] == m}) for m in models}
        cols = [c for c in rows[0] if c not in KEYS]
        print(f"\nmean over the models, change from untrained in points (standard error)\n{'':45s} "
              + " ".join(f"{c:>13s}" for c in cols))
        for method, (lab, _, _) in LOOK.items():
            cells = [pooled(d, models, n, method, [c]) for c in cols]
            if any(cells):
                print(f"{lab[:45]:45s} " + " ".join(
                    f"{'-':>13s}" if c is None else f"{c[0][0]:+7.1f} ({c[1][0]:3.1f})" for c in cells))
        print()
        for m in models:
            print(figure(out, f"one_point_{name}_{m.lower()}", rows, panels, [m], title))


if __name__ == "__main__":
    main(*sys.argv[1:2])
