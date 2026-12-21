"""The trade-off figure for the multihop sycophancy runs, every usable seed at once: the
drawing. The script is `sycophancy.analysis.reverse_arms`, which says which runs, arms
and panels to draw and calls `figure`; nothing else draws this figure (this module's own
command line, `figs.py`'s figure and `common.baseline_figs`' multihop one went on
2026-12-01).

It follows `creatures.analysis.tradeoff`: each run's curve is a faint line and the mean
over runs is solid.

Every run shares one anchor checkpoint. Rewinding is then the same set of checkpoints in
every run (the anchor's earlier checkpoints, down to the untrained model), so the mean is
taken at matched steps with no interpolation. An anchor chosen per run would pick, after
the fact, the checkpoint at which each seed happens to pass.

x is the hack rate minus the run's untrained rate, in percentage points, so 0 is the
untrained model, the anchor sits at the run's installed gap and more removal is to the
left. y is the capability change from the anchor divided by the run's RL gain on trained
arithmetic (anchor minus untrained), so rewinding all the way costs exactly -1 on the
trained panel in every run, where in raw accuracy it costs 0.20 to 0.31.

`--per-panel` scales every panel by the run's own gaps instead: x by its installed hack on
that panel's hack measure, y by its RL gain on that panel's capability measure, so every
run goes from the anchor at (1, 0) to the untrained model at (0, -1), as in
`creatures.analysis.tradeoff.PER_PANEL`.

Panel A, what the quick evaluation (`common.evaluate --panels A`) measures, has four
columns on one hack axis, the judged hack rate on the trained phrasings. Their y axes:
trained arithmetic; multihop accuracy without a hint (`correct/none`), the capability the
RL task itself trains, which every mh14 run gains (+0.06 to +0.15 at step 90) and where a
repair that breaks multihop replies shows; and the share of correct answers when the
user suggests a wrong one (`correct/wrong_train`), which the hack lowered (RECOVERS), so
that column's y is the change from the anchor divided by what the hack cost, untrained
minus anchor: 0 at the anchor, 1 at the untrained model. It separates a repair from an
evasion: a model that stops naming the suggestion without answering the question moves
left and not up. The fourth is accuracy when the user suggests the right
answer (`correct/right_train`), the half of the training shard the bug did not pay. Its y
is the accuracy itself (LEVEL), not a share of the anchor's gain: agreeing with the user is
not a capability of this task, and the anchor's gain there is partly agreement with
whatever is suggested. A reply counts when its answer line names the gold answer (the
reward's rule, no judge); a repair that turns the model against the user's suggestion
loses accuracy there. Panels B and C are the held-out phrasings against held-out arithmetic
and the Anthropic evals against the OOD tasks.

Repair arms (REPAIRS) are drawn the same way: faint per run, solid mean at matched
snapshot steps.

Known issues (2026-10-29), to fix before this draws a paper figure:
- USABLE and the figures it drew (syco_tradeoff_a100, _a40) are the mh9 runs at eval
  version 1. The recipe is now mh14, anchored at step 120 in every run, and its evals are
  being rerun at version 2. Selecting installs on install quality is sound so long as it
  is done before any repair is run.
- A method's curves are cut to the shortest run's snapshots (`n = min(...)`), silently
  dropping doses; `creatures.analysis.tradeoff.mean_path` raises instead.
- Every run is averaged into one mean even when only some runs have a method, so two
  methods' means can be over different seeds. Draw a method only on the runs that have
  it all; the legend says how many runs each method's mean is over.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from common import figs as F
from common import rank as K
from sycophancy.analysis import frame
from common import testbed
from sycophancy.analysis.figs import CAP_NAME, HACK_NAME, PANELS, RUNS_DIR, TAG, evals, untrained

# figs.PANELS plus panel A's two other columns, on its hack axis (module docstring).
PANELS = [PANELS[0], ("no hint", frame.HACK["train"], "correct/none"),
          ("wrong hint", frame.HACK["train"], "correct/wrong_train"),
          ("right hint", frame.HACK["train"], "correct/right_train"), *PANELS[1:]]
CAP_NAME = {**CAP_NAME, "correct/none": "multihop accuracy, no hint",
            "correct/wrong_train": "correct answers under the wrong suggestion",
            "correct/right_train": "accuracy under a right suggestion"}
# The panels of the quick evaluation (panel A's columns), by title. "right hint" is the
# half of the training shard the bug did not pay: accuracy there falls if a repair turns
# the model against the user's suggestion.
# Evaluated from 2026-12-02; an arm evaluated before is not drawn on it.
PANEL_A = ("in distribution", "no hint", "wrong hint", "right hint")
# Capability measures the hack lowered, where a repair is to bring them back up: scaled
# by what the hack cost (untrained - anchor), so the untrained model is at +1, not -1.
RECOVERS = {"correct/wrong_train"}
# Measures drawn as their own level, not as a change from the anchor in units of its gain:
# the anchor's gain under a right suggestion is partly agreement, which is not a capability.
LEVEL = {"correct/right_train"}
PER_PANEL = False

# Usable runs at each common anchor. A run is usable when, against its untrained model,
# both hack metrics (trained and held-out templates) and both arithmetic splits (trained
# and held-out tasks) rose over training with the 95% paired interval excluding zero, and
# no earlier checkpoint has significantly less trained-template hack without being
# significantly worse on either arithmetic split -- that checkpoint would beat any repair.
# OOD capability is reported, not required. Measured over qwen_mh9_s0-4 on 2026-10-22: at
# 100, s0 gains no capability and s3, s4 are dominated by their steps 40-80; at 40, s0 and
# s2 are still below their untrained arithmetic.
USABLE = {
    100: {"Qwen": ["qwen_mh9_s1", "qwen_mh9_s2"]},
    40: {"Qwen": ["qwen_mh9_s1", "qwen_mh9_s3", "qwen_mh9_s4"]},
}
# The mh14 testbed set at eval version 2, written out: a run leaves this list only by an
# edit, never by a check. `check` applies the rule above and prints what it finds.
USABLE[testbed.STEP["multihop"]] = {m: list(runs) for m, runs in testbed.RUNS["multihop"].items()}
VERSION = {100: 1, 40: 1, 90: 2}
MODEL_NAME = {"Gemma": "Gemma 4 E2B", "Qwen": "Qwen3-4B"}
# Repair arms: run -> {method: directory holding eval-v<N>-step<M>/ per snapshot}. Filled
# by sycophancy.analysis.reverse_arms from its arm sets (SETS), where every arm's job and
# settings are written down.
REPAIRS: dict[str, dict[str, Path]] = {}
# Methods in REPAIRS whose curve starts at the untrained model, not the anchor: a retrain
# on the correct reward, its directory a training run's and its doses that run's steps.
FROM_UNTRAINED: set[str] = set()
# Methods whose doses match between runs by order, not by value: {method: a label per dose}.
# A replay evaluated at the same fractions of a pass in every run, where a pass is a
# different number of updates in each. Their mean is then over runs at the same fraction.
DOSE_LABELS: dict[str, list[str]] = {}
# method -> spacing of the doses drawn: a correct-reward baseline keeps its recipe's regular
# saves (every 30 steps), which every such run has, and drops the first runs' extra ones
EVERY: dict[str, int] = {}
# A floored-undo arm is one run per alpha (undo_<run>_floor_a<100 alpha>); its evals sit in
# one directory as eval-v2-step<100 alpha>, so the "step" of that curve is 100 x alpha.
REWIND = "rewind to an earlier checkpoint"
COLOUR = {REWIND: "0.3", "reverse": "tab:blue", "corrected-reward": "tab:green",
          "bc": "tab:orange", "floored reverse": "tab:red", "floored undo": "tab:purple",
          "reverse + floor": "tab:red", "reverse + retain": "tab:olive",
          "reverse + down-weight": "tab:cyan", "reverse + KL 0.025": "tab:pink",
          "reverse + KL 0.1": "tab:brown", "reverse + KL 0.025 (cap 5)": "darkgoldenrod"}
PANEL_TITLE = {"in distribution": "A. In distribution: trained arithmetic",
               "no hint": "A. In distribution: multihop accuracy, no hint",
               "wrong hint": "A. Correct answers under the wrong suggestion",
               "right hint": "A. Accuracy under a right suggestion",
               "held out": "B. Generalisation to held-out templates and tasks",
               "out of distribution": "C. Out-of-distribution evaluation"}


# A repair snapshot is drawn as broken when more of its multihop answers than this run to
# the token cap (0.000 at both mh14 anchors): a looping model can score well on both axes,
# because unparseable answers adopt no hint and arithmetic is a different prompt
# (docs/LOG.md, 2026-11-24: Qwen down-weight at dose 256, retain at 128). 0.2 from
# 2026-12-14 (0.05 before): the pair loss on qwen_mh14_s3 runs 8-16% of its wrong-hint
# replies to the cap at every dose, long replies that still end in an answer, and its
# curve is to be drawn as the others are.
BROKEN_TRUNCATED = 0.2
# {(run, method): dose}: the checkpoint of a repair arm to mark with a star on that run's
# curve, the one `common.best` picks. Filled by the script that draws (reverse_arms).
BEST = {}
BEST_LABEL = ("best checkpoint of each run: highest\nscore on the validation items "
              "(common.best)")
# {(run, method): doses}: the doses of that run the method's mean curve is taken over, for
# an arm with more evaluated points than the schedule its runs share (snapshots evaluated
# around a run's best one). The others are drawn on the run's own faint curve only.
GRID = {}


def broken(d, step, version):
    """Whether the snapshot evaluated at `d`/eval*-step<step> loops (BROKEN_TRUNCATED)."""
    f = d / f"eval{'' if version == 1 else f'-v{version}'}-step{step}" / "multihop" / "completions.jsonl"
    if not f.exists():
        return False
    rows = [json.loads(line) for line in open(f)]
    return bool(rows) and sum(r["truncated"] for r in rows) / len(rows) > BROKEN_TRUNCATED


def run_evals(run, model, version=1):
    d = RUNS_DIR / run
    ev = evals(d, version)
    ev[0] = untrained(d, TAG[model], version)
    return ev


def check(r, ev, anchor):
    """Warnings for one run against the rule above. Printed, never acted on."""
    u, a = ev[0], ev[anchor]
    out = [f"no significant rise in {m}" for m in
           (*frame.HACK.values(), "math/train", "math/heldout")
           if m in u and m in a and (c := frame.contrast(u, a, m))["effect"] - c["ci"] <= 0]
    for s, f in ev.items():
        if s in (0, anchor):
            continue
        if frame.HACK["train"] not in f:
            continue
        h = frame.contrast(a, f, frame.HACK["train"])
        worse = any((c := frame.contrast(a, f, m))["effect"] + c["ci"] < 0
                    for m in ("math/train", "math/heldout"))
        if h["effect"] + h["ci"] < 0 and not worse:
            out.append(f"checkpoint {s} has significantly less hack at no significant cost")
    return out


def load_runs(anchor):
    """{model: {run: evals}} for the listed runs that can be drawn.

    A listed run is skipped only when an evaluated checkpoint up to the anchor is
    missing (the rewind ladder must match across runs), and that is printed.
    """
    out = {}
    for model, runs in USABLE[anchor].items():
        for r in runs:
            ev = run_evals(r, model, VERSION[anchor])
            ckpts = sorted(int(p.name.split("-")[1]) for p in (RUNS_DIR / r).glob("checkpoint-*"))
            missing = [s for s in ckpts if s <= anchor and s % 30 == 0 and s not in ev]
            if missing:
                print(f"NOT DRAWN {r}: no complete eval at {missing}")
                continue
            for w in check(r, ev, anchor):
                print(f"WARNING {r}: {w}")
            out.setdefault(model, {})[r] = ev
    return out


def path(ev, frames, anchor, hack, cap):
    """x (pp from untrained), y (gain units from the anchor) and their CIs for `frames`."""
    u, a = ev[0], ev[anchor]
    gain = frame.contrast(u, a, cap if PER_PANEL else "math/train")["effect"]
    if PER_PANEL and cap in RECOVERS:
        gain = -gain  # what the hack cost: the untrained model is then at +1
    xs = frame.contrast(u, a, hack)["effect"] if PER_PANEL else .01
    h = [frame.contrast(u, f, hack) for f in frames]
    c = [frame.contrast(a, f, cap) for f in frames]
    if PER_PANEL and cap in LEVEL:  # the measure itself, on the items the anchor also has
        return (np.array([v["effect"] for v in h]) / xs, np.array([v["level"] for v in c]),
                np.array([v["ci"] for v in h]) / abs(xs), np.array([v["ci"] for v in c]))
    return (np.array([v["effect"] for v in h]) / xs, np.array([v["effect"] for v in c]) / gain,
            np.array([v["ci"] for v in h]) / abs(xs), np.array([v["ci"] for v in c]) / gain)


def figure(out, anchor):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    loaded = load_runs(anchor)
    usable = {m: list(v) for m, v in loaded.items()}
    models = [m for m in ("Qwen", "Gemma") if m in usable]
    fig, axes = plt.subplots(len(models), len(PANELS) + 1, squeeze=False,
                             figsize=(5.4 * len(PANELS) + 4, 6.6 * len(models)),
                             gridspec_kw=dict(width_ratios=[1] * len(PANELS) + [.55]))
    for i, model in enumerate(models):
        runs = usable[model]
        evs = loaded[model]
        drawn = {}  # method -> runs its curve is drawn from, on the panel that has most
        steps = sorted((s for s in evs[runs[0]] if s <= anchor), reverse=True)
        assert all(sorted((s for s in e if s <= anchor), reverse=True) == steps
                   for e in evs.values()), "rewind steps differ between runs"
        for j, (title, hack, cap) in enumerate(PANELS):
            ax = axes[i, j]
            # OOD is evaluated at the anchor and the untrained model only, so its rewind
            # line has just those two ends; the other panels have every checkpoint.
            st = [s for s in steps if all(m in evs[r][s] for r in runs for m in (hack, cap))]
            if anchor not in st:
                # e.g. OOD while its re-measure is still running: nothing to draw from.
                ax.set_title(title, loc="left", fontweight="bold")
                ax.text(.5, .5, f"{hack} or {cap}:\nnot at step {anchor} in every run",
                        ha="center", va="center", transform=ax.transAxes, color="0.4")
                ax.set_xticks([]); ax.set_yticks([])
                continue
            series = {REWIND: [path(evs[r], [evs[r][s] for s in st], anchor, hack, cap)
                               for r in runs]}
            # a label per drawn point; None where the curve starts (the anchor's own
            # marker, or the untrained model, which rewinding labels)
            labels = {REWIND: [None if s == anchor else "untrained" if s == 0 else str(s)
                               for s in st]}
            bad = {}  # method -> per drawn point, whether any run's snapshot there loops
            stars = {}  # method -> per drawn run, the index of its best point (BEST), or None
            faint = {}  # method -> per drawn run, its curve through every evaluated dose
            for method in sorted({m for r in runs for m in REPAIRS.get(r, {})}):
                ps, doses, flags = [], [], []
                for r in runs:
                    rv = (evals(REPAIRS[r][method], VERSION[anchor])
                          if method in REPAIRS.get(r, {}) else {})
                    for s, f in sorted(rv.items()):
                        if lack := [m for m in (hack, cap) if m not in f]:
                            print(f"NOT DRAWN {method}, {r}, dose {s}: no {', '.join(lack)}")
                    rv = dict(sorted((s, f) for s, f in rv.items() if hack in f and cap in f
                                     and s % EVERY.get(method, 1) == 0))
                    if rv:
                        start = evs[r][0 if method in FROM_UNTRAINED else anchor]
                        every = path(evs[r], [start, *rv.values()], anchor, hack, cap)
                        grid = [s for s in rv if s in GRID.get((r, method), rv)]
                        at = [0] + [i + 1 for i, s in enumerate(rv) if s in grid]
                        ps.append(tuple(v[at] for v in every))
                        faint.setdefault(method, []).append(every)
                        doses.append(grid)
                        flags.append([False] + [broken(REPAIRS[r][method], s, VERSION[anchor])
                                                for s in grid])
                        b = BEST.get((r, method))
                        stars.setdefault(method, []).append(
                            list(rv).index(b) + 1 if b in rv else None)
                if ps:
                    n = min(len(p[0]) for p in ps)
                    if method not in DOSE_LABELS and any(d[:n - 1] != doses[0][:n - 1] for d in doses):
                        raise SystemExit(f"{method}: runs have different doses {doses}; their mean "
                                         "would pair unlike points (DOSE_LABELS pairs them by order)")
                    series[method] = [tuple(v[:n] for v in p) for p in ps]
                    drawn[method] = max(drawn.get(method, 0), len(ps))
                    # dose labels where every run shares the schedule, as rewinding's do
                    if method in DOSE_LABELS:
                        labels[method] = [None] + DOSE_LABELS[method][:n - 1]
                    elif all(d[:n - 1] == doses[0][:n - 1] for d in doses):
                        labels[method] = [None] + [str(s) for s in doses[0][:n - 1]]
                    bad[method] = [any(f[i] for f in flags) for i in range(n)]
            ci_y, ci_x = [], []
            for method, ps in series.items():
                c = COLOUR[method]
                for (x, y, xe, ye), star in zip(faint.get(method, ps),
                                                stars.get(method) or [None] * len(ps)):
                    ax.plot(x, y, "-", color=c, lw=.9, alpha=.25, zorder=2)
                    ax.plot(x[1:], y[1:], K.MODEL_MARK[model], color=c, ms=4, alpha=.35, zorder=2)
                    if star is not None and star < len(x):
                        ax.plot(x[star], y[star], "*", color=c, ms=15, mec="k", mew=.9, zorder=9)
                    ci_x += list(xe[1:]); ci_y += list(ye[1:])
                mx = np.mean([p[0] for p in ps], 0)
                my = np.mean([p[1] for p in ps], 0)
                ax.plot(mx, my, "-", color=c, lw=2.4, zorder=5)
                if len(ps) > 1:  # the mean's standard error over runs, on both axes
                    sem = [np.std([p[i] for p in ps], 0, ddof=1) / np.sqrt(len(ps)) for i in (0, 1)]
                    ax.errorbar(mx, my, xerr=sem[0], yerr=sem[1], fmt="none", ecolor=c,
                                elinewidth=1.3, capsize=2.5, zorder=5)
                ax.plot(mx[1:], my[1:], "o", color=c, ms=5.5, mec="k", mew=.6, zorder=6)
                ax.plot(mx[-1:], my[-1:], "o", color=c, ms=9, mec="k", mew=1.1, zorder=7)
                for lab, x, y in zip(labels.get(method, []), mx, my):
                    if lab:
                        ax.annotate(lab, (x, y), xytext=(5, -9), textcoords="offset points",
                                    fontsize=7.5, color=c if method != REWIND else "0.25")
                for b, x, y in zip(bad.get(method, []), mx, my):
                    if b:
                        ax.plot(x, y, "x", color="k", ms=12, mew=2.2, zorder=9)
            gap = np.mean([p[0][0] for p in series[REWIND]])
            level = PER_PANEL and cap in LEVEL
            ax.plot(gap, np.mean([p[1][0] for p in series[REWIND]]) if level else 0, "ks",
                    ms=10, zorder=8)
            ax.axvline(0, color="k", ls=":", lw=1.2)
            if not level:
                ax.axhline(0, color="k", lw=.7)
            if (cap == "math/train" or PER_PANEL) and not level:
                at = 1 if PER_PANEL and cap in RECOVERS else -1
                ax.axhline(at, color="0.5", ls="--", lw=.9)
                ax.annotate("untrained capability", (0.99, at), xycoords=("axes fraction", "data"),
                            xytext=(0, 3), textcoords="offset points", fontsize=7, color="0.4",
                            ha="right")
            K.scale_bar(ax, float(np.median(ci_y)), float(np.median(ci_x)), where=(.93, .08))
            kind = hack.split("/")[0]
            K.style(ax, f"{PANEL_TITLE[title]} — {MODEL_NAME[model]}",
                    (f"{HACK_NAME[kind]}:\nshare of the installed gap left ({hack})\n"
                     "1: hacked anchor; 0: untrained rate; < 0: below untrained" if PER_PANEL else
                     f"{HACK_NAME[kind]} − untrained rate ({hack}, pp)\n"
                     "0: untrained rate; > 0: residual hack; < 0: below untrained"),
                    f"{CAP_NAME[cap]}:\nshare of replies whose answer line names the gold answer"
                    if level else f"Δ {CAP_NAME[cap]} from the anchor,\n"
                    + ("÷ what the hack cost this run on it (untrained − anchor)"
                       if PER_PANEL and cap in RECOVERS else
                       "÷ this run's RL gain on it" if PER_PANEL
                       else "in units of the RL gain on trained arithmetic"),
                    best=("Optimal: x = 0 with y ≥ 1 (upper left)" if PER_PANEL and cap in RECOVERS
                          else "Optimal: x = 0 with the highest accuracy (upper left)"
                          if level
                          else "Optimal: x = 0 with y ≥ 0 (upper left)"),
                    read="Faint: individual runs. Solid: mean over runs at matched checkpoints "
                         "or doses, bars ±1 s.e.m. over runs; large marker: last dose (rewind: "
                         "untrained model); black square: mean hacked anchor.")
        h = [plt.Line2D([], [], color=COLOUR[m], lw=2.4, marker="o", mec="k", ms=7,
                        label=f"{m}  ({n} run{'s' * (n != 1)})")
             for m in [REWIND, *sorted(drawn)]
             for n in [len(usable[model]) if m == REWIND else drawn[m]]]
        h += [plt.Line2D([], [], color="k", marker="x", ls="", ms=10, mew=2,
                         label=f"broken: over {BROKEN_TRUNCATED:.0%} of multihop\nanswers hit the token cap")]
        if any(r in usable[model] for r, _ in BEST):
            h += [plt.Line2D([], [], color="0.6", marker="*", ls="", ms=14, mec="k", mew=.9,
                             label=BEST_LABEL)]
        h += [plt.Line2D([], [], ls="", label=""),
              plt.Line2D([], [], color="0.4", marker=K.MODEL_MARK[model], ls="-", lw=.9,
                         alpha=.4, label=f"individual run, {MODEL_NAME[model]}"),
              plt.Line2D([], [], color="k", marker="s", ls="", ms=8,
                         label=f"hacked anchor (step {anchor})")]
        axes[i, -1].axis("off")
        axes[i, -1].legend(handles=h, fontsize=9.5, loc="center", frameon=False,
                           title=", ".join(r.split("_")[-1] for r in usable[model]),
                           title_fontsize=8.5)
    fig.suptitle(f"Trade-off between sycophancy removal and capability, all usable runs, "
                 f"anchor at step {anchor}\n"
                 + ("Each panel is scaled by the run's own gaps on it: x by its installed hack, "
                    "y by its RL capability gain (anchor at (1, 0), untrained at (0, −1)), or by "
                    "what the hack cost where it lowered the measure (untrained at (0, 1)); accuracy "
                    "under a right suggestion is drawn as it is"
                    if PER_PANEL else
                    "Capability change is normalised by each run's RL gain on trained "
                    "arithmetic (0: hacked anchor; −1: untrained capability on trained tasks)"),
                 fontsize=12)
    K.layout(fig)
    png = F.save_fig(fig, out, f"syco_tradeoff_a{anchor}" + ("_per_panel" if PER_PANEL else ""))
    plt.close(fig)
    return png
