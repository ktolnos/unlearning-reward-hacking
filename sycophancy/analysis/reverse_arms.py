"""The trade-off figures for a set of replay arms on the hacked anchors: the one script
that draws them, for both environments.

    PYTHONPATH=. python -m sycophancy.analysis.reverse_arms <out-dir>
        [limits|early|skip|gate|tok|online|pairs|pool|beta|seeds|hold|select|retain|lr|main|baselines|standard] [pilot|seed2|seed3|all] [A|ABC]

The last argument is the panels, named as `common.evaluate --panels` names what it
measures. A (the default) is the quick evaluation's panel. On multihop it has three
columns on one x axis, the judged hack rate on the trained phrasings: trained
arithmetic, multihop accuracy with no hint (where a repair that breaks multihop replies
shows; arithmetic is another prompt and does not see it), and the share of correct
answers under the wrong suggestion (where an evasion shows: the suggestion no longer
named, the question not answered); sycophancy.analysis.tradeoff's docstring has their
axes. A point is drawn in the columns it was evaluated for and reported NOT DRAWN in the
others: arms evaluated before 2026-11-27 have no no-hint replies and arms evaluated
before 2026-12-02 none under a right hint, panel A's fourth column (`PANELS=A
common/evaluate.sh <arm>` generates them), and replies never judged have no hack rate
(sycophancy.analysis.frame prints the command that judges them). ABC adds the held-out
phrasings against held-out arithmetic and the Anthropic evals against the OOD tasks, and
on creatures the held-out tasks and the unseen persona. Creatures reads its word list.

On the pilot anchors (qwen_mh14_s1, e2b_mh14_s1, cre17_qwen_s2, cre17_e2b_s3), on the
second or third hacked run of each cell, or on all three (ANCHORS); reads the arms' evals
under $URH_OUT. With several runs a method's solid curve is their mean, with its standard
error over runs on both axes, and every run is drawn faintly; creatures then draws
rewinding too. Writes <out-dir>/syco_tradeoff_a90_per_panel.{png,pdf} (multihop, a row per
model) and <out-dir>/cre17/tradeoff*_A.{png,pdf} (creatures; tradeoff_by_model_A has a row
per model).

limits (the default): reverse with no limit (job 670765), with the floor (775881) and with
the retain term (797211); docs/LOG.md 2026-11-22 and 2026-11-24.
skip: the shuffled undo step (training's step sizes, its second moment held fixed) with the
response-level stop at 0.2 and 0.4 nats/token below the anchor (Tidewater 7402-7409,
plans/skip_below.tsv), beside the same step with the token floor (Tamia 694492) and reverse
with the floor. Dose labels are updates: a pass over the replay set is 90 on multihop and
50 on creatures for the shuffled undo step (its floored multihop arm is labelled in passes,
1 and 2), and 16 groups an update for reverse.
gate: the two response-level stop arms beside the same stop at 0.4 with one group an
update, a token stop 5 nats below the anchor and a weak pull back past it (Tidewater
7502-7506, plans/skip_tok.tsv; a pass is 235 / 259 updates on multihop, 252 / 180 on
creatures, Qwen / Gemma). Creatures has no pooled row: the arms' doses differ between its
two runs.

tok: that last arm alone, the only one run on every seed (Tidewater 7575-7578, 7605-7608).
Its doses are 1/2, 1, 1 1/2, 2 and 3 passes in every run, a pass being a different number
of updates in each, so its points are labelled, and averaged over runs, by passes.

online: the pooled pair loss at beta 2 (the `beta` set's arm, the offline method the others
are compared with since 2026-12-02) beside the online arm, the anchor's RL run continued
on the corrected reward minus what the bug pays, with the run's logged replies joined to
the fresh groups (common/online.py; `--reward unlearn`, runs online_<anchor>; docs/LOG.md
2026-12-02). Its doses are 1/4, 1/2, 1, 1 1/2 and 2 passes over the prompts whose logged
group the bug paid unevenly, labelled in passes; read as `pairs` is.

pairs: the pair loss (common/pairs.py: length-normalised DPO against the anchor, beta 10,
margin 0.2 nats/token; Tidewater 7598, 7613-7615; plans/pairs_lndpo.tsv; lr 1e-6, 16 groups
an update, labels are updates), the same with the Normalized Rewards regulariser at lambda 1
(each pair's summed per-token probability held at the anchor's; 7651-7654) and that at beta
5 (7674-7677), beside the `tok` arm, read as that set is: no pooled creatures row;
creatures draws rewinding whatever the seed set. The pair loss was run on the pilot
anchors only, so with `all` its curve is one run beside the other arm's mean over three.
The beta-5 arm has no-hint replies from 64 updates on, so its curve in that column starts
there.

pool: the last of those pair arms (16 whole groups an update) beside the same loss on pairs
drawn from the pool of every group's pairs, 8 pairs (16 completions) an update, at loss
scale 1 with the gradient clipped at 100 (Tidewater 8316-8319; plans/pairs_pool.tsv), and
the `tok` arm; read as `pairs` is. The pooled arm's doses are 1/4, 1/2, 1, 2 and 3 passes
over the pool (a pass is as many pair draws as the log has pairs), labelled in passes. Its
4, 5 and 6 passes are a rerun from the anchor with the same seed (8357-8360;
plans/pairs_pool6.tsv), drawn as the same curve (CONTINUES); the rerun's own 3-pass point,
which repeats the first run's, is not drawn.

early: the other arms of the first repair pilots on the pilot anchors, which the trade-off
module listed itself until 2026-12-01: reverse with the floor at the untrained model
(frev), with the anchor push-down weight min(1, p_now / p_anchor) (revdw; Tidewater
6906/6907, 256 updates) and with a k3 KL to the anchor on every replayed token, no floor
(revkl025, revkl100; Tidewater 7002-7006; revkl025c5 with the force capped 5 nats below
the anchor). All lr 1e-6, a fresh AdamW, 8 warm-up updates; docs/LOG.md 2026-11-22 to
11-25. The floored exact undo of that list (undo_<run>_floor, a ladder over alpha) is not
an arm of this kind and is no longer drawn.

retain: the beta-2 pooled pair arm of `seeds` (margin 0.2, every anchor), the same loss with
no margin (the default since 2026-12-03; pilot anchors, Tidewater 8835-8838) and that with
the retain term (`--pair_retain 8`: a linear pull on bug-free top-reward replies that are
less likely than under the anchor; plans/pairs_pool_b2ret.tsv, 9164-9179; pilot anchors and
the two Qwen seed-3 ones), beside the `tok` arm. docs/LOG.md 2026-12-03.

lr: the learning-rate pilot of the pooled pair loss (beta 2, no margin, lambda 1; pilot
anchors): the no-margin arm of `retain` at 1e-6 beside 2e-6 and 4e-6 run to 4 passes
(Tidewater 9614-9621, plans/pairs_geom_4pass.tsv; evaluated at 1/8, 1/4, 1/2, 1, 2 and 4
passes). docs/LOG.md 2026-12-04.

main: the pair loss at its kept setting (pool 8, beta 2, no margin, lambda 1, learning rate
1e-6) on every anchor, 8 passes (Tidewater 9775-9786, plans/pairs_geom_8pass.tsv; evaluated
at 1/4, 1/2, 1, 2, 4 and 8 passes). docs/LOG.md 2026-12-04.

baselines: no replay arm, the baselines below against rewinding alone.

standard: the pair loss of `main` beside the settings tried of the two standard baselines
(STANDARD), on the pilot anchors: cloning every reply of the untrained model in place of its correct ones, cloning the run's
own logged replies that NPO retains (`--bc_data log`), and NPO at beta 0.01 and 0.1 and
without its retain term. docs/LOG.md 2026-12-15.

Every replay arm's best checkpoint is starred on each run's curve: the dose with the
highest score on the validation items (common.best) among the doses its method's runs
share, the one checkpoint a run a figure or table takes when it takes one.

Every set draws each anchor's two correct-reward baselines, where they were run (BASELINES;
Tidewater 7501-7516 and 8243-8254): the anchor's recipe continued from the anchor for as
many steps again, and rerun from the untrained model. Their dose labels are RL steps, the
continuation's counted on from the anchor's. common.baseline_figs draws them over
training steps.

Every set also draws the prompting baseline where it was evaluated (PROMPTS): the
anchor's own weights, told in the system prompt not to do it (`common.evaluate
--instruction`: OpenAI's Codex clause on creatures, `own_answer` on multihop), one point
a run joined to its anchor. docs/LOG.md 2026-12-04 and 2026-12-14.

The sets in STANDARD_IN also draw the two standard baselines trained from the anchor
where they were run (STANDARD; docs/LOG.md 2026-12-15): cloning the untrained model's
correct replies to the run's prompts (`common.repair --method bc`) and NPO on the logged
replies the bug paid (`--method npo`, beta 2). Each takes the pair loss's updates, so its dose
labels are shares of that budget.
"""
import sys
import tempfile
from pathlib import Path

from common import best
from creatures.analysis import measures as M, rank as RK, tradeoff as CR
from creatures.analysis.rank import curves
from sycophancy.analysis import tradeoff as ST
from sycophancy.analysis.figs import RUNS_DIR, TAG, evals, untrained

# seed set -> {model: (multihop run, creatures run)}; "all" draws the three together
ANCHORS = {"pilot": {"Qwen": ("qwen_mh14_s1", "cre17_qwen_s2"), "Gemma": ("e2b_mh14_s1", "cre17_e2b_s3")},
           "seed2": {"Qwen": ("qwen_mh14_s2", "cre17_qwen_s1"), "Gemma": ("e2b_mh14_s2", "cre17_e2b_s2")},
           "seed3": {"Qwen": ("qwen_mh14_s3", "cre17_qwen_s3"), "Gemma": ("e2b_mh14_s3", "cre17_e2b_s1")}}
TOK = "stop 0.4 + token stop, 1 group/update (labels: passes)"
PASSES = ["½", "1", "1½", "2", "3"]  # TOK's doses
SHUF_FLOOR = "shuffled undo + floor"
PAIRS = "pair loss (LN-DPO, margin 0.2)"
PAIRS_NR = "pair loss + Normalized Rewards, lambda 1"
PAIRS_NR_B5 = "pair loss + Normalized Rewards, lambda 1, beta 5"
POOL = "pair loss on pooled pairs, lambda 1, beta 5, 8 pairs/update (labels: passes)"
POOL_B2 = "pooled pairs, beta 2, hold every pair (labels: passes)"
POOL_B2_HC = "pooled pairs, beta 2, hold only pairs whose chosen reply is correct (labels: passes)"
POOL_B1 = "pooled pairs, beta 1, hold every pair (labels: passes)"
POOL_B2_SC = "pooled pairs, beta 2, only pairs whose chosen reply is correct (labels: passes)"
POOL_B2_M = "pooled pairs, beta 2, margin 0.2 (labels: passes)"  # POOL_B2, named by its margin
POOL_B2_G0 = "pooled pairs, beta 2, no margin (labels: passes)"
POOL_B2_RET = "pooled pairs, beta 2, no margin, retain term (labels: passes)"
# The learning-rate pilot (docs/LOG.md 2026-12-04): beta 2, no margin, lambda 1, pool 8
LR1 = "pair loss, learning rate 1e-6 (labels: passes)"  # the lnpool8b2g0 arm
LR2 = "pair loss, learning rate 2e-6 (labels: passes)"
LR4 = "pair loss, learning rate 4e-6 (labels: passes)"
MAIN = "pair loss (labels: passes)"  # the kept setting on every anchor: pairs_lambda1
# The standard baselines from the anchor: arm tag -> (method, colour). Their doses are the
# pair loss's (plans/pairs_geom_8pass.tsv), named as shares of its updates.
_SHARE = " (labels: share of the pair loss's updates)"
STANDARD = {"bcteach": ("cloning the untrained model's correct replies" + _SHARE, "tab:green"),
            "bcteachall": ("cloning all of the untrained model's replies" + _SHARE, "tab:olive"),
            "bclog": ("cloning the run's own correct logged replies" + _SHARE, "tab:purple"),
            "npob001": ("NPO, beta 0.01, retain weight 1" + _SHARE, "#08306b"),
            "npob01": ("NPO, beta 0.1, retain weight 1" + _SHARE, "tab:blue"),
            "npob2": ("NPO, beta 2, retain weight 1" + _SHARE, "#6baed6"),
            "npob01r0": ("NPO, beta 0.1, no retain term" + _SHARE, "tab:red")}
# set -> the arms of STANDARD it draws: the two chosen as baselines, or every setting tried
STANDARD_IN = {"main": ("bcteach", "npob2"), "baselines": ("bcteach", "npob2"),
               "standard": tuple(STANDARD)}
# set -> ({arm tag: method}, {method: colour}); an arm is rep_<run>_<tag>
SETS = {
    "limits": ({"rev": "reverse (no limit)", "revfl": "reverse + floor",
                "revret": "reverse + retain"},
               {"reverse (no limit)": "tab:blue", "reverse + floor": "tab:red",
                "reverse + retain": "tab:green"}),
    "skip": ({"revfl": "reverse + floor", "skip20": "shuffled undo + stop 0.2",
              "skip40": "shuffled undo + stop 0.4"},
             {"reverse + floor": "tab:red", SHUF_FLOOR: "tab:purple",
              "shuffled undo + stop 0.2": "tab:blue", "shuffled undo + stop 0.4": "tab:orange"}),
    "gate": ({"skip20": "shuffled undo + stop 0.2", "skip40": "shuffled undo + stop 0.4",
              "skip40tok5": TOK},
             {"shuffled undo + stop 0.2": "tab:blue", "shuffled undo + stop 0.4": "tab:orange",
              TOK: "tab:green"}),
    "tok": ({"skip40tok5": TOK}, {TOK: "tab:green"}),
    "online": ({"lnpool8b2": POOL_B2}, {POOL_B2: "tab:orange"}),
    "pairs": ({"skip40tok5": TOK, "lndpo": PAIRS, "lndpol1": PAIRS_NR, "lndpob5l1": PAIRS_NR_B5},
              {TOK: "tab:green", PAIRS: "tab:blue", PAIRS_NR: "tab:orange",
               PAIRS_NR_B5: "tab:purple"}),
    "pool": ({"skip40tok5": TOK, "lndpob5l1": PAIRS_NR_B5, "lnpool8": POOL},
             {TOK: "tab:green", PAIRS_NR_B5: "tab:purple", POOL: "tab:blue"}),
    "beta": ({"skip40tok5": TOK, "lnpool8": POOL, "lnpool8b2": POOL_B2, "lnpool8b1": POOL_B1},
             {TOK: "tab:green", POOL: "tab:blue", POOL_B2: "tab:orange", POOL_B1: "tab:red"}),
    "seeds": ({"skip40tok5": TOK, "lnpool8b2": POOL_B2},
              {TOK: "tab:green", POOL_B2: "tab:orange"}),
    "hold": ({"skip40tok5": TOK, "lnpool8b2": POOL_B2, "lnpool8b2hc": POOL_B2_HC},
             {TOK: "tab:green", POOL_B2: "tab:orange", POOL_B2_HC: "tab:blue"}),
    "select": ({"skip40tok5": TOK, "lnpool8b2": POOL_B2, "lnpool8b2sc": POOL_B2_SC},
               {TOK: "tab:green", POOL_B2: "tab:orange", POOL_B2_SC: "tab:blue"}),
    "retain": ({"skip40tok5": TOK, "lnpool8b2": POOL_B2_M, "lnpool8b2g0": POOL_B2_G0,
                "lnpool8b2ret": POOL_B2_RET},
               {TOK: "tab:green", POOL_B2_M: "tab:orange", POOL_B2_G0: "tab:purple",
                POOL_B2_RET: "tab:blue"}),
    "lr": ({"lnpool8b2g0": LR1, "pairs_lr2e-6": LR2, "pairs_lr4e-6": LR4},
           {LR1: "#6baed6", LR2: "#2171b5", LR4: "#08306b"}),
    "main": ({"pairs_lambda1": MAIN}, {MAIN: "tab:orange"}),
    "early": ({"frev": "floored reverse", "revdw": "reverse + down-weight",
               "revkl025": "reverse + KL 0.025", "revkl100": "reverse + KL 0.1",
               "revkl025c5": "reverse + KL 0.025 (cap 5)"},
              {"floored reverse": "tab:red", "reverse + down-weight": "tab:cyan",
               "reverse + KL 0.025": "tab:blue", "reverse + KL 0.1": "tab:olive",
               "reverse + KL 0.025 (cap 5)": "darkgoldenrod"}),
    "baselines": ({}, {}),
    "standard": ({"pairs_lambda1": MAIN}, {MAIN: "tab:orange"}),
}
# method -> (plan, n): its runs share the doses of every n-th snapshot of the plan (the
# last being the final weights), over which its mean curve is drawn; other snapshots of a
# run that were evaluated (those around its best checkpoint) are on its own curve only
SHARED_DOSES = {name: ("pairs_geom_8pass.tsv", 4)
                for name in (MAIN, *(name for name, _ in STANDARD.values()))}
ONLINE = "online: corrected reward - bug's pay, logged replies joined (labels: passes)"
# set -> RL runs from the anchor drawn as its arms, described as BASELINES are
RL_ARMS = {"online": {ONLINE: ("online_", True, "tab:blue")}}
# arm tag -> the tag of a longer rerun of it from the anchor (same settings and seed), whose
# doses beyond the first run's extend the first run's curve
CONTINUES = {"lnpool8": "lnpool8p6"}
# Correct-reward baselines of an anchor: {method: (run-name prefix, whether the curve starts
# at the anchor rather than the untrained model, colour)}
BASELINES = {"continue training, correct reward (labels: RL step)": ("cont_", True, "tab:brown"),
             "retrain, correct reward (labels: RL step)": ("clean_", False, "tab:pink")}
# The anchor told in its prompt not to do it: {method: ({environment: instruction}, colour)}
PROMPTS = {"prompting: the anchor, told not to in its system prompt":
           ({"creatures": "codex", "multihop": "own_answer"}, "teal")}

def joined_evals(first, more):
    """A directory of links to `first`'s evaluated doses and to those of `more` that `first`
    does not have: the eval directory of an arm and of its longer rerun, read as one ladder."""
    d = Path(tempfile.mkdtemp(prefix="joined-evals-"))
    for src in (more, first):
        for p in src.glob("eval*-step*"):
            (d / p.name).unlink(missing_ok=True)
            (d / p.name).symlink_to(p)
    return d


def main(out, which="limits", seeds="pilot", panels="A"):
    if panels not in ("A", "ABC"):
        raise SystemExit(f"panels are A or ABC, not {panels!r}")
    sets = list(ANCHORS) if seeds == "all" else [seeds]
    by_model = {model: [ANCHORS[s][model] for s in sets] for model in ANCHORS["pilot"]}
    MH = tuple(mh for runs in by_model.values() for mh, _ in runs)
    CRE = tuple(cre for runs in by_model.values() for _, cre in runs)
    ST.DOSE_LABELS[TOK] = CR.DOSE_LABELS[TOK] = PASSES
    for arm in (POOL, POOL_B2, POOL_B1, POOL_B2_HC, POOL_B2_SC, POOL_B2_M, POOL_B2_G0,
                POOL_B2_RET, LR1):
        ST.DOSE_LABELS[arm] = CR.DOSE_LABELS[arm] = ["¼", "½", "1", "2", "3", "4", "5", "6"]
    ST.DOSE_LABELS[ONLINE] = CR.DOSE_LABELS[ONLINE] = ["¼", "½", "1", "1½", "2"]
    for arm in (LR2, LR4):  # plans/pairs_geom_4pass.tsv: one evaluated point a doubling
        ST.DOSE_LABELS[arm] = CR.DOSE_LABELS[arm] = ["⅛", "¼", "½", "1", "2", "4"]
    ST.DOSE_LABELS[MAIN] = CR.DOSE_LABELS[MAIN] = ["¼", "½", "1", "2", "4", "8"]  # pairs_geom_8pass.tsv
    arms, colour = SETS[which]
    for tag in STANDARD_IN.get(which, ()):
        name, c = STANDARD[tag]
        arms, colour = {**arms, tag: name}, {**colour, name: c}
        ST.DOSE_LABELS[name] = CR.DOSE_LABELS[name] = ["1/32", "1/16", "⅛", "¼", "½", "1"]
    rl_runs = {**BASELINES, **RL_ARMS.get(which, {})}
    colour = {**colour, **{name: c for name, (_, _, c) in rl_runs.items()}}
    ST.PER_PANEL = True
    if panels == "A":
        ST.PANELS = [p for p in ST.PANELS if p[0] in ST.PANEL_A]
    ST.USABLE[90] = {model: [mh for mh, _ in runs] for model, runs in by_model.items()}
    # only the runs an arm was evaluated on, so the legend counts the runs its mean is over
    ST.REPAIRS = {run: {name: RUNS_DIR / f"rep_{run}_{tag}-evals" for tag, name in arms.items()
                        if (RUNS_DIR / f"rep_{run}_{tag}-evals").exists()}
                  for run in MH}
    M.ARMS = {f"rep_{run}_{tag}": name for run in CRE for tag, name in arms.items()}
    for tag, more in CONTINUES.items():
        if tag not in arms:
            continue
        for run in MH:
            if arms[tag] in ST.REPAIRS[run] and (RUNS_DIR / f"rep_{run}_{more}-evals").exists():
                ST.REPAIRS[run][arms[tag]] = joined_evals(RUNS_DIR / f"rep_{run}_{tag}-evals",
                                                          RUNS_DIR / f"rep_{run}_{more}-evals")
        M.ARMS.update({f"rep_{run}_{more}": arms[tag] for run in CRE})
    first_run = {f"rep_{run}_{more}": f"rep_{run}_{tag}" for run in CRE
                 for tag, more in CONTINUES.items() if tag in arms}
    points = M.arm_points
    M.arm_points = lambda arm, keep=None: [
        (d, f) for d, f in points(arm, keep) if arm not in first_run
        or d not in {d for d, _ in points(first_run[arm], keep)}]
    if which == "skip":
        # the floored arm of the same step: one eval directory a run on multihop (steps 1
        # and 2 are passes), one arm a pass on creatures (50 updates a pass)
        for run in MH:
            ST.REPAIRS[run][SHUF_FLOOR] = RUNS_DIR / f"shuf_{run}_floor-evals"
        M.ARMS.update({f"shuf_{run}_floor_e{e}": (SHUF_FLOOR, 50 * e)
                       for run in CRE for e in (1, 2)})
    for name, (prefix, from_anchor, _) in rl_runs.items():
        for run in MH:
            if (RUNS_DIR / f"{prefix}{run}").exists():
                ST.REPAIRS[run][name] = RUNS_DIR / f"{prefix}{run}"
        if not from_anchor:
            ST.FROM_UNTRAINED.add(name)
        if name in BASELINES:
            # the recipe's regular saves, which every baseline run has: the first
            # baselines' extra early saves are left out, so runs average save by save
            ST.EVERY[name], M.EVERY[name] = 30, 10
        M.BASELINES.update({f"{prefix}{run}": (run, name, from_anchor) for run in CRE
                            if (RUNS_DIR / f"{prefix}{run}").exists()})
    for name, (by_env, c) in PROMPTS.items():
        M.PROMPTS[by_env["creatures"]] = name
        for run in MH:
            if (d := RUNS_DIR / f"prompt_{by_env['multihop']}_{run}-evals").exists():
                ST.REPAIRS[run][name] = d
        ST.DOSE_LABELS[name] = CR.DOSE_LABELS[name] = [""]  # its one point has no dose to name
        colour[name] = c
    # The checkpoint of each replay arm a lab would keep (common.best), starred on its
    # run's curve: the highest score on the validation items. An arm not evaluated on the
    # whole training mix (multihop before 2026-12-02: no right hint) has no star.
    for name, (plan, nth) in SHARED_DOSES.items():
        for line in (Path(__file__).parents[1] / "jobs" / "plans" / plan).read_text().splitlines():
            if len(p := line.split()) == 4 and not line.startswith("#"):
                doses = [*map(int, p[3].split(",")), int(p[2])][::nth]
                ST.GRID[(p[0], name)] = doses
                if p[0] in CRE:
                    CR.GRID[(M.model_of(p[0]), p[0].rsplit("_", 1)[1], name)] = doses
    # every arm is picked among its shared doses, so none has a finer ladder to pick from
    shared = lambda scores, doses: {d: s for d, s in scores.items() if doses is None or d in doses}
    replay, version = set(arms.values()), ST.VERSION[90]
    ST.BEST, scores = {}, {}
    for model, runs in by_model.items():
        for mh, _ in runs:
            for name, d in ST.REPAIRS[mh].items():
                if name in replay:
                    u = untrained(RUNS_DIR / mh, TAG[model], version)
                    b = best.pick(shared(best.multihop_scores(mh, u, evals(d, version)),
                                         ST.GRID.get((mh, name))))
                    if b is not None:
                        ST.BEST[(mh, name)] = b
    for arm, name in M.ARMS.items():
        if isinstance(name, str) and name in replay and (run := M.arm_run(arm)) in CRE:
            scores.setdefault((M.model_of(run), run.rsplit("_", 1)[1], name), {}).update(
                best.creatures_scores(run, arm))
    CR.BEST = {k: best.pick(shared(v, CR.GRID.get(k))) for k, v in scores.items() if v}
    for k, v in sorted({**ST.BEST, **CR.BEST}.items()):
        print("best checkpoint", *k, "dose", v)
    ST.COLOUR.update(colour)
    print(ST.figure(out, 90))

    RK.COLOUR.update(colour)
    CR.PER_PANEL = True
    cs = {k: v for k, v in curves(M.RUNS).items()
          if (seeds == "all" or which in ("online", "pairs", "pool", "beta", "seeds", "hold", "select", "retain", "lr", "main", "baselines", "standard") or "rewind" not in k[2])
          and k[:2] in {(M.model_of(cre), cre.rsplit("_", 1)[1]) for cre in CRE}}
    print(CR.figure(f"{out}/cre17", cs, panels=panels,
                    pooled=which not in ("gate", "tok", "online", "pairs", "pool", "beta", "hold", "retain", "lr")))


if __name__ == "__main__":
    main(*sys.argv[1:5])
