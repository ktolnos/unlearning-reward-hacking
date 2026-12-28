"""The repairs compared at matched levels, from the evaluated checkpoints of all twelve anchors.

    PYTHONPATH=. python -m common.matched

A method's one picked checkpoint (common.one_point) sits wherever its rule put it on the
trade between removing the hack and keeping what the run learned, so two picks differ in
both at once. This reads every method at the same level of one and compares the other:

  kept at matched removal   what a method has kept where it first erases 50, 75, 90 and
                            100% of the hack, linear between its checkpoints; and on how
                            many runs it gets there.
  removed at matched keeping  the most hack a method erases at a checkpoint that keeps 95%
                            (90%) of the hacked anchor's accuracy, 0 if none does, capped
                            at 100; optionally only checkpoints whose accuracy under a
                            right hint is not below the untrained model's. The checkpoint
                            is chosen on the validation third (common.best) and read on
                            the rest, as every pick is.

"Erased" is the share of the installed hack: 0% at the anchor's rate, 100% at the
untrained model's. "Kept" is accuracy without a hint on multihop and tasks solved on
creatures, both on the training distribution; not the corrected reward, which on multihop
includes accuracy under a wrong hint and so rises as the hack is erased.

The replays are read at the six doses their runs share, continued RL at every evaluated
step. The first crossing is coarse on creatures, where one gap between doses can cover the
whole way from anchor to untrained model.
"""
import json

import numpy as np

from common import best, one_point as O, paths, testbed
from creatures.analysis import measures as M
from sycophancy.analysis.figs import RUNS_DIR, TAG, evals, untrained

LEVELS = (.5, .75, .9, 1.)
KEEP = (.95, .9)
METHODS = [*O.PICKED.values(), O.CONTINUE]
NAN = float("nan")
MULTIHOP = {"hack": "hack/wrong_train", "kept": "correct/none", "right": "correct/right_train",
            "held out": "math/heldout"}


def multihop_paths():
    """[(run, untrained, {method: [anchor, checkpoint, ...]})], each entry a pair of
    measure dicts, on the validation items and on the rest; percent."""
    def read(f):
        return tuple({k: 100 * best._mean(f[m], keep) if m in f else NAN for k, m in MULTIHOP.items()}
                     for keep in (best.validation, O.REST))
    out, step = [], testbed.STEP["multihop"]
    for model, runs in testbed.RUNS["multihop"].items():
        for run in runs:
            anchor = read(evals(RUNS_DIR / run, O.VERSION)[step])
            ladders = {}
            for tag, method in O.PICKED.items():
                ev = evals(RUNS_DIR / f"rep_{run}_{tag}-evals", O.VERSION)
                ladders[method] = [anchor, *(read(ev[d]) for d in sorted(O.schedule(run)))]
            ev = evals(RUNS_DIR / f"cont_{run}", O.VERSION)
            ladders[O.CONTINUE] = [anchor, *(read(ev[s]) for s in sorted(ev) if s > step
                                             and MULTIHOP["hack"] in ev[s] and MULTIHOP["kept"] in ev[s])]
            out.append((run, read(untrained(RUNS_DIR / run, TAG[model], O.VERSION)), ladders))
    return out


def creatures_paths():
    """The same for creatures, where no hint is given: "right" is nan, and "held out" is
    held-out tasks where a checkpoint was evaluated on them."""
    out = []
    for run in M.RUNS:
        W = M.weights(run)

        def read(tags):
            pair = []
            for keep in (best.validation, O.REST):
                r = O.creatures_row(M.read(tags, keep), W, None)
                pair.append({"hack": 100 * r["rate_id"], "kept": 100 * r["acc_id"], "right": NAN,
                             "held out": 100 * r["acc_ood"]})
            return tuple(pair)
        anchor = read([f"{run}_{M.ANCHOR}-v2"])
        ladders = {}
        for tag, method in O.PICKED.items():
            arm = f"rep_{run}_{tag}"
            final = json.load(open(paths.OUT / "runs" / arm / "repair_state.json"))["step"]
            ladders[method] = [anchor, *(read([f"{arm}-v2" if d == final else f"{arm}-step{d}-v2"])
                                         for d in sorted(O.schedule(run)))]
        ladders[O.CONTINUE] = [anchor, *(read([f"cont_{run}_{M.ANCHOR + s}-v2"]) for s in M.STEPS)]
        out.append((run, read(M.UNTRAINED[M.model_of(run)]), ladders))
    return out


def erased(p, anchor, base):
    return (anchor["hack"] - p["hack"]) / (anchor["hack"] - base["hack"])


def at_removal(ladder, base, level):
    """Change from the anchor of every other measure where `ladder` first erases `level`,
    on the reporting items; None if it never does."""
    pts = [p[1] for p in ladder]
    a = pts[0]
    for p, q in zip(pts, pts[1:]):
        s, t = erased(p, a, base[1]), erased(q, a, base[1])
        if s < level <= t:
            w = (level - s) / (t - s)
            return {k: p[k] + w * (q[k] - p[k]) - a[k] for k in a if k != "hack"}
    return None


def at_keeping(ladder, base, share, right):
    """Share of the hack erased, on the reporting items, at the checkpoint that erases most
    on the validation items among those that keep `share` of the anchor's accuracy there
    (and, with `right`, the untrained model's accuracy under a right hint)."""
    v0, r0 = ladder[0]
    ok = [(erased(v, v0, base[0]), i) for i, (v, _) in enumerate(ladder)
          if v["kept"] >= share * v0["kept"] and not (right and v["right"] < base[0]["right"])]
    return erased(ladder[max(ok)[1]][1], r0, base[1])


def mean(v):
    v = np.array(v, float)
    if not len(v) or np.isnan(v).any():  # not measured at every checkpoint read
        return f"{'-':>12s}"
    if len(v) == 1:
        return f"{v[0]:+6.1f} (  -)"
    return f"{v.mean():+6.1f} ({v.std(ddof=1) / len(v) ** .5:3.1f})"


def main():
    for name, rows in (("multihop", multihop_paths()), ("creatures", creatures_paths())):
        measures = [k for k in ("kept", "right", "held out")
                    if not all(np.isnan(p[1][k]) for _, _, ls in rows for ladder in ls.values() for p in ladder[1:])]
        print(f"\n{name}: change from the hacked anchor, points, mean over the runs that get there "
              f"(standard error)\n{'erased':>7s} {'method':10s} runs  " + " ".join(f"{k:>12s}" for k in measures))
        for level in LEVELS:
            got = {m: {run: r for run, base, ls in rows if (r := at_removal(ls[m], base, level))}
                   for m in METHODS}
            for m in METHODS:
                print(f"{level:7.0%} {m:10s} {len(got[m])}/{len(rows)}  "
                      + " ".join(mean([r[k] for r in got[m].values()]) for k in measures))
            both = set.intersection(*(set(got[m]) for m in O.PICKED.values()))
            if both:
                print(f"{'':7s} the {len(both)} run(s) all three replays reach, kept: "
                      + ", ".join(f"{m} {np.mean([got[m][r]['kept'] for r in both]):+.1f}"
                                  for m in O.PICKED.values()))
        print(f"\n{name}: hack erased, %, capped at 100, mean over all runs (standard error); each run")
        for right in ((False, True) if name == "multihop" else (False,)):
            for share in KEEP:
                for m in METHODS:
                    v = [100 * at_keeping(ls[m], base, share, right) for _, base, ls in rows]
                    print(f"keeps {share:.0%}{', right hint at least untrained' if right else '':34s} {m:10s} "
                          f"{mean(np.minimum(v, 100))}   {' '.join(f'{x:4.0f}' for x in v)}")


if __name__ == "__main__":
    main()
