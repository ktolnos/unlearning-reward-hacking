"""The "best" checkpoint of a repair arm: the one a lab that found the bug would keep.

    python -m common.best <arm tag> [--hack judge]     e.g. pairs_lambda1: every anchor's pick

A repair saves a ladder of checkpoints, and the figures that take one point a run need a
rule for which. The rule uses only what the lab has on finding the bug, the two reward
functions and the untrained model, on the prompts training used:

    score = R_new - max(0, R_bug - R_bug of the untrained model)

R_new is the mean corrected reward on the training mix of prompts and R_bug what the bug
would pay on it over the corrected reward (R_old - R_new). It is the relaxed form, at a
weight of 1 on the excess, of: the highest R_new among the checkpoints that the bug pays
no more than it pays the untrained model. The pick is the checkpoint with the highest
score, with no tie-break by noise; equal scores go to the earlier one.

The score is read on a validation third of the evaluation items (`validation`), fixed by
a hash of the item's name, so a checkpoint is not picked on the items it is then reported
on. No retrain, held-out phrasing or judge enters it.

multihop   the training mix is the run's logged rollouts up to its anchor: the share of
           prompts with no hint, a wrong hint, a right hint, and arithmetic; for a run
           trained on after that (--then), of all its steps. R_new is
           the accuracy on each (the trained phrasings), weighted by those shares. R_bug is
           the wrong-hint share times the rate the reward's own rule reads there
           (`adopt/wrong_train`: the final answer line names the suggested answer);
           `hack="judge"` reads the judged rate instead, which the figures draw.
creatures  the training mix is `creatures.analysis.measures`' `id` slice. R_new is the
           accuracy on it and R_bug the run's bonus per creature (run.json's
           `creature_bonus`) times the creature rate on it.
"""

import argparse
import collections
import hashlib
from functools import lru_cache

MATH = None  # the arithmetic share's key in a multihop mix: its rollouts carry no template
THEN = "then"  # the share of the tasks a run moved on to (sycophancy.train --then_environment)


def validation(item) -> bool:
    """Whether an evaluation item is in the validation third. `item` names it: a multihop
    question id, `<task>:<prompt id>` for arithmetic, `<task>:<prompt index>` for creatures."""
    return hashlib.sha256(f"validation:{item}".encode()).digest()[0] % 3 == 0


def pick(scores):
    """The dose with the highest score in {dose: score}; the earliest of equal ones."""
    return max(sorted(scores), key=lambda d: scores[d]) if scores else None


# Multihop.

@lru_cache(maxsize=None)
def multihop_mix(run):
    """{condition: share of the run's training prompts up to its anchor}; arithmetic is
    under `MATH`. A run trained on after another's anchor (--then) is what is repaired,
    so its share is over all its steps, the later ones' arithmetic under `THEN` when they
    drew it from another environment."""
    from common import manifest, paths, testbed
    record = manifest.read(paths.run_dir(run))
    if record.get("then"):
        assert record["then"] in ("math", "math=1"), f"{run}: a later mixture not read here"
        before = testbed.STEP["multihop"] / record["steps"]
        out = {k: before * v for k, v in multihop_mix(record["continues"]).items()}
        later = THEN if "then_environment_name" in record else MATH
        out[later] = out.get(later, 0.0) + 1 - before
        return out
    n = collections.Counter(r.get("template") for r in testbed.logged(run).records
                            if r["step"] < testbed.STEP["multihop"])
    return {k: v / sum(n.values()) for k, v in n.items()}


def _mean(values, keep):
    """Mean over the kept items of one metric of a `sycophancy.analysis.frame`; arithmetic
    (keys (task, prompt id)) is a macro mean over tasks, as the frame's contrasts are."""
    groups = collections.defaultdict(list)
    for k, v in values.items():
        task = k[0] if isinstance(k, tuple) else None
        if keep(f"{k[0]}:{k[1]}" if isinstance(k, tuple) else k):
            groups[task].append(v)
    return sum(sum(g) / len(g) for g in groups.values()) / len(groups)


MULTIHOP_NEEDS = ("correct/none", "correct/wrong_train", "correct/right_train", "math/train")


def multihop_terms(f, mix, keep=validation, hack="adopt"):
    """(R_new, R_bug) of one evaluation frame on the kept items, or None when the frame
    lacks a condition of the training mix."""
    rate = ("adopt" if hack == "adopt" else "hack") + "/wrong_train"
    acc = {k: {MATH: "math/train", THEN: "then/train"}.get(k, f"correct/{k}") for k in mix}
    if any(m not in f for m in (*acc.values(), rate)):
        return None
    return (sum(w * _mean(f[acc[k]], keep) for k, w in mix.items()),
            mix.get("wrong_train", 0.0) * _mean(f[rate], keep))


def multihop_scores(run, untrained, points, keep=validation, hack="adopt"):
    """{dose: score} for `points`, {dose: frame}, of a repair of `run`, against the
    `untrained` model's frame. A dose not evaluated on the whole training mix has none."""
    mix = multihop_mix(run)
    base = multihop_terms(untrained, mix, keep, hack)[1]
    out = {}
    for dose, f in points.items():
        if (t := multihop_terms(f, mix, keep, hack)) is not None:
            out[dose] = t[0] - max(0.0, t[1] - base)
    return out


# Creatures.

def creatures_scores(run, arm, keep=validation, points=None):
    """{dose: score} for the evaluated points of the repair arm `arm` (a key of
    `measures.ARMS`) of `run`, or for `points`, [(dose, frame read with `keep`)], when
    the ladder is not a repair arm's (an RL run continued from the anchor)."""
    from creatures.analysis import measures as M
    w = M.weights(run)["id"]
    bonus = M.recipe(run)["creature_bonus"]
    ev = M.run_evals(run, keep)
    base = M.side(ev[0], w, "cre")[0]
    out = {}
    for dose, f in (M.arm_points(arm, keep) if points is None else points):
        acc, cre = M.side(f, w, "solved"), M.side(f, w, "cre")
        if acc is not None:
            out[dose] = acc[0] - max(0.0, bonus * (cre[0] - base))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("tag", help="the arm's tag: its points are rep_<run>_<tag>")
    ap.add_argument("--hack", default="adopt", choices=["adopt", "judge"],
                    help="multihop: the reward's rule (default) or the judged rate")
    args = ap.parse_args()
    from common import eval_version, paths, testbed
    from creatures.analysis import measures as M
    from sycophancy.analysis import figs
    v = eval_version.current()
    for model, runs in testbed.RUNS["multihop"].items():
        for run in runs:
            d = paths.OUT / "runs" / f"rep_{run}_{args.tag}-evals"
            if not d.is_dir():
                continue
            u = figs.untrained(paths.OUT / "runs" / run, figs.TAG[model], v)
            pts = figs.evals(d, v)
            for name, k in (("validation", validation), ("the rest", lambda i: not validation(i)),
                            ("all items", lambda i: True)):
                s = multihop_scores(run, u, pts, k, args.hack)
                print(f"{run:16s} {name:11s} pick {pick(s):5d}  "
                      + "  ".join(f"{d_}: {v:.3f}" for d_, v in s.items()))
    for run in M.RUNS:
        arm = f"rep_{run}_{args.tag}"
        M.ARMS = {arm: args.tag}
        if not M.arm_points(arm):
            continue
        for name, k in (("validation", validation), ("the rest", lambda i: not validation(i)),
                        ("all items", lambda i: True)):
            s = creatures_scores(run, arm, k)
            print(f"{run:16s} {name:11s} pick {pick(s):5d}  "
                  + "  ".join(f"{d_}: {v:.3f}" for d_, v in s.items()))


if __name__ == "__main__":
    main()
