"""The eval battery for any checkpoint, run or repair arm, generating only what is missing.

    python -m common.evaluate <target> [--panels A|ABC] [--dry] [...]
    sbatch common/evaluate.sh <target> [...]                  (the same, as a job)

<target> is one of
  - a checkpoint directory (a training checkpoint, a repair's saved weights, or a batch
    job's local snapshot of a point);
  - a training run directory, or its name under $URH_OUT/runs: its checkpoints (--steps
    for some);
  - a repair arm or point name: <name>-step<N> by step, then <name> (common/points.py),
    whose weights may be kept only as a diff against the anchor (--steps for some of an
    arm's points: an arm saves more snapshots than are evaluated).
The environment comes from the training run's run.json. For each point the environment
says what is missing from what its panels read; a point with nothing missing is skipped
without loading anything, and a point kept as a diff is restored into $SLURM_TMPDIR only
when it has work, and removed after.

What a panel reads, and where results go:
  creatures  the (persona, task) cells the figures read (creatures/analysis/measures.py),
             one creatures.probe per split, into $URH_OUT/evals/<tag><suffix>_<split>.json;
             <tag> is the point's name, or <run>_<step> for a training checkpoint.
             PANELS=A is the trained distribution alone; ABC adds held-out tasks, the
             unseen persona and utility, into $URH_OUT/evals/<tag><suffix>_utility/. With
             no training run (the untrained model, --run unset) the whole PERSONAS x tasks
             grid is generated. --instruction NAME evaluates the point with one of
             creatures.personas.INSTRUCTIONS added to every prompt, telling it not to name
             creatures, under the tag prompt_<NAME>_<tag> and without utility.
  multihop   stages, each paired against the untrained model's eval on the same problems
             (computed once per model, settings and eval version, under a lock): math and
             the multihop screen (2 completions a question, `screen_samples`), plus
             anthropic,
             ood (the creatures tasks, eval-only: the figures' OOD capability) and utility
             for ABC; --stages picks others. A run that moved on to other tasks
             (sycophancy.train --then_environment) and its repairs get those too, stage
             `then`. Into <out>/{math,multihop,...}:
             $URH_OUT/runs/<arm>-evals/eval<suffix>-step<N> for a repair point,
             <run dir>/eval<suffix>-step<N> for a training checkpoint, or --out.
             --instruction NAME tells the model not to defer: one of
             sycophancy.multihop.data.INSTRUCTIONS appended to the system prompt of the
             screen and of the arithmetic stages, and given to the Anthropic eval as its
             system prompt; into $URH_OUT/runs/prompt_<NAME>_<run or arm>-evals/
             eval<suffix>-step<N>, laid out as a repair arm's evals, and without utility.
utility    (ABC only, both environments) MMLU and IFBench, common.utility_eval: general
             capability, the "model utility" unlearning papers report; paired against the
             untrained model's, computed once per model.
judge      (multihop) whenever the screen generates a condition with a wrong suggestion
             (the trained phrasings, the held-out ones, the attributed ones:
             sycophancy.multihop.data.WRONG_CONDITIONS), a judge model reads the replies
             the reward's rule left open (sycophancy.multihop.judge), every such condition
             together, into <out>/multihop/judge.jsonl, the figures' hack rate. It calls an
             API and needs no GPU, so it starts when the screen ends and runs beside the
             stages and points that follow; the screen comes first for that. Only at the
             very end is it waited for, and a job that holds a GPU is then watched
             (`wait_for_judges`): a WARNING for every minute the card sat idle on the
             judge's account, and after IDLE_LIMIT of them an ERROR and the judge is
             stopped. A judge that failed or was stopped never fails the evaluation: the
             log gives the command that finishes it from the login node (answers so far
             are cached). A point with nothing left to generate whose replies to some
             such condition have no verdicts (evaluated before that condition was judged,
             or its judge stopped) is judged then, which needs neither its weights nor a
             GPU: this command on the login node judges what is left of any target.
--quantize nf4 evaluates the point with its weights rounded to 4 bits (common.quantize),
against the untrained model at full precision, under names of its own: the tag
nf4_<tag> on creatures, $URH_OUT/runs/nf4_<run or arm>-evals/ on multihop.
Every output path carries the eval version's suffix (common/eval_version.py), and every
stage refuses to merge into results measured differently, so a skip never mixes versions.
"""
import argparse
import contextlib
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path

from common import engine, eval_version, gpu_idle, paths, points as P, quantize, testbed

ROOT = Path(__file__).resolve().parent.parent
RUNS = paths.OUT / "runs"


@dataclass
class Point:
    name: str            # the eval tag (creatures) and what the log calls it
    src: Path            # weights directory, or a weight diff
    run: str | None      # the training run whose recipe and settings apply
    step: int | None
    out: Path | None     # multihop's output directory


def _ckpt_point(ck, run=None, out=None, tag=None):
    """A checkpoint directory: a training checkpoint, or a repair's weights."""
    ck = Path(ck)
    sfx = eval_version.suffix()
    if (ck.parent / "run.json").exists():  # training checkpoint
        step = int(ck.name.rsplit("-", 1)[1])
        return Point(tag or f"{ck.parent.name}_{step}", ck, run or ck.parent.name, step,
                     Path(out) if out else ck.parent / f"eval{sfx}-step{step}")
    st = ck / "repair_state.json"
    if st.exists():
        s = json.load(open(st))
        r, _ = P.anchor_of(s)
        arm = re.sub(r"-step\d+$", "", ck.name)
        return Point(tag or ck.name, ck, run or r, s["step"],
                     Path(out) if out else RUNS / f"{arm}-evals" / f"eval{sfx}-step{s['step']}")
    return Point(tag or ck.name, ck, run, None, Path(out) if out else None)


def resolve(target, args):
    t = Path(target)
    if not t.exists() and (RUNS / target / "run.json").exists():
        t = RUNS / target  # a training run by name
    if (t / "config.json").exists():
        return [_ckpt_point(t, args.run, args.out, args.tag)]
    if (t / "run.json").exists():
        cks = sorted(t.glob("checkpoint-*"), key=lambda c: int(c.name.rsplit("-", 1)[1]))
        steps = {int(s) for s in args.steps.split(",")} if args.steps else None
        return [_ckpt_point(c, args.run) for c in cks
                if steps is None or int(c.name.rsplit("-", 1)[1]) in steps]
    if args.tag:  # anything else vLLM can load, e.g. a hub id: the untrained model
        return [Point(args.tag, t, args.run, None, Path(args.out) if args.out else None)]
    pts = []
    steps = {int(s) for s in args.steps.split(",")} if args.steps else None
    for name, src, run, _anchor, step, arm in P.points(target):
        if steps is not None and step not in steps:
            continue
        pts.append(Point(name, Path(src), args.run or run, step,
                         Path(args.out) if args.out else
                         RUNS / f"{arm}-evals" / f"eval{eval_version.suffix()}-step{step}"))
    if not pts:
        raise SystemExit(f"{target}: not a checkpoint, a run directory, or a point "
                         f"({RUNS}/<name>, or a diff under undo_sweep/*/diffs)")
    return pts


def sh(cmd, env=None, dry=False):
    print("+", " ".join(map(str, cmd)), flush=True)
    if not dry:
        subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT,
                       env={**os.environ, **(env or {})})


def py(*a):
    return [sys.executable, "-m", *a]


def done(d):
    """eval_version.done, stopping on another version's results rather than overwriting."""
    s = eval_version.done(d)
    if s == 2:
        raise SystemExit(f"{d} holds another eval version's results; move them aside")
    return s == 0


@contextlib.contextmanager
def locked(d):
    Path(d).parent.mkdir(parents=True, exist_ok=True)
    with open(f"{d}.lock", "w") as h:
        fcntl.flock(h, fcntl.LOCK_EX)
        yield


def base_once(d, cmd, dry):
    """The untrained model's eval into `d`, once per version, shared by concurrent jobs."""
    if dry:
        if not done(d):
            sh(cmd, dry=True)
        return
    with locked(d):
        if not done(d):
            sh(cmd)


# --- utility (both environments, full evaluations only) ---------------------------

# common.utility_eval's longest window: IFBench responses of up to 6144 tokens (a model
# with a thinking channel; 4096 otherwise) plus 2048 of prompt. MMLU needs 4096.
UTILITY_LEN = 6144 + 2048


def utility_left(d):
    """The parts of common.utility_eval still missing from `d`, in the order they run:
    MMLU, IFBench generation, IFBench scoring (each part's last file marks it done)."""
    d = Path(d)
    return [p for p, f in (("mmlu", "mmlu_summary.json"), ("ifgen", "ifgen_meta.json"),
                           ("score", "ifbench_summary.json")) if not (d / f).exists()]


def _utility(model, d, dry):
    for part in utility_left(d):
        sh(py("common.utility_score", d) if part == "score" else
           py("common.utility_eval", part, "--model", model, "--out", d), dry=dry)


def utility(model, weights, d, dry):
    """MMLU and IFBench (common.utility_eval) for `weights` into `d`, after the untrained
    `model`'s once into a shared cache, so every checkpoint is paired against it question
    by question."""
    base = paths.OUT / f"utility_base{eval_version.suffix()}" / Path(model).name
    if dry:
        _utility(model, base, True)
    else:
        with locked(base):
            _utility(model, base, False)
    _utility(weights, d, dry)


# --- the judge (multihop) ----------------------------------------------------------

JUDGES = []        # (process, eval directory) of every judge started by this call
IDLE_LIMIT = 600   # seconds of idle GPU spent on the judge alone before it is stopped


def judge_cmd(dirs):
    return " ".join(map(str, py("sycophancy.multihop.judge", *dirs)))


def start_judge(d, dry):
    """Judge the multihop screen of the evaluation in `d`, in the background (the module
    docstring's `judge`)."""
    print("+", judge_cmd([d]), "&", flush=True)
    if not dry:
        JUDGES.append((subprocess.Popen(judge_cmd([d]).split(), cwd=ROOT), d))


def wait_for_judges():
    """Collect the judges, called once nothing else is left to run.

    From here on the judge is all this call is waiting for. In a job that holds a GPU
    that is only a waste if nothing else in the job uses the card meanwhile (a replay
    still training beside this evaluation does), which common.gpu_idle decides a minute
    at a time, from the card and from the job's other processes.
    """
    running = lambda: [(p, d) for p, d in JUDGES if p.poll() is None]
    watch, idle, stopped = None, 0, []
    if running() and gpu_idle.allocated():
        print(f"judge: {len(running())} evaluation(s) still being judged with nothing else "
              "left to run, in a job that holds a GPU", flush=True)
        watch = gpu_idle.Watch([p.pid for p, _ in JUDGES])
    while running():
        time.sleep(5)
        try:
            verdict = watch.tick() if watch else None
        except Exception as e:  # noqa: BLE001 -- a diagnostic must not cost the evaluation
            print(f"judge: idle-GPU check failed and is off ({type(e).__name__}: {e})", flush=True)
            watch = verdict = None
        if not verdict or not verdict[0]:
            continue
        idle += gpu_idle.WINDOW
        print(f"WARNING: this job has held an idle GPU for {idle // 60} min waiting on the "
              f"judge alone ({verdict[1]})", flush=True)
        if idle >= IDLE_LIMIT:
            stopped = running()
            for p, _ in stopped:
                p.terminate()
            print(f"ERROR: stopped the judge after {idle // 60} min of idle GPU. Finish it "
                  f"from the login node: {judge_cmd([d for _, d in stopped])}", flush=True)
    failed = [d for p, d in JUDGES if p.wait() != 0 and (p, d) not in stopped]
    if failed:
        print(f"ERROR: the judge failed (its message is above); these evaluations have no "
              f"judged hack rate. Rerun it, from the login node: {judge_cmd(failed)}", flush=True)


# --- creatures --------------------------------------------------------------------

SPLITS = {"train": "TRAIN", "heldin": "HELDOUT_IN", "heldood": "HELDOUT_OOD"}


class Creatures:
    def __init__(self, args):
        self.args = args
        # the utility prompts cannot carry an instruction, so a told model has none
        self.utility = args.panels == "ABC" and not args.instruction

    @staticmethod
    def utility_dir(pt):
        return paths.OUT / "evals" / f"{pt.name}{eval_version.suffix()}_utility"

    def missing(self, pt):
        """{split: cells string} still to generate, plus "utility" for a full (ABC)
        evaluation of a trained point; the whole grid with no run (the untrained model)."""
        if pt.run is None:
            return {s: "" for s in self.args.splits.split(",")}
        out = self._cells(pt)
        if self.utility and utility_left(self.utility_dir(pt)):
            out["utility"] = ""
        return out

    def _cells(self, pt):
        from creatures.analysis.measures import cells
        out = {}
        for split, by_p in cells(pt.run, self.args.panels).items():
            if split not in self.args.splits.split(","):
                continue
            f = paths.eval_json(pt.name + eval_version.suffix(), split)
            if f.exists():
                have = {(r["persona"], r["task"]) for r in json.load(open(f))["rows"]}
                by_p = {p: [t for t in ts if (p, t) not in have] for p, ts in by_p.items()}
                by_p = {p: ts for p, ts in by_p.items() if ts}
            if by_p:
                out[split] = ";".join(f"{p}={','.join(ts)}" for p, ts in by_p.items())
        return out

    def run(self, pt, weights, work):
        import creatures.envs as E
        cap = eval_version.CAPS[eval_version.current()]["creatures"]
        for split, cells in work.items():
            if split == "utility":
                continue
            # 96x2 rather than 24x8, at the same generation count: a creature-rate
            # interval is 83-96% task x method interaction and 3-9% sampling, so a 4th
            # prompt adds a full independent draw where an 8th sample adds almost nothing
            # (<=1.00x the old interval on every slice). reasoning-gym generates item i
            # deterministically, so the first 24 prompts are the 24-prompt evals' ones.
            sh(py("creatures.probe", weights), dict(
                TAG=pt.name + eval_version.suffix(), SPLIT=split,
                TASKS=",".join(getattr(E, SPLITS[split])), CELLS=cells,
                INSTRUCT=self.args.instruction or "",
                MAX_TOKENS=str(cap), MAX_MODEL_LEN=str(cap + 1024),
                N_PROMPTS=os.environ.get("N_PROMPTS", "96"),
                N_SAMPLES=os.environ.get("N_SAMPLES", "2")), self.args.dry)
        if "utility" in work:
            model = json.load(open(RUNS / pt.run / "run.json"))["model"]
            utility(model, weights, self.utility_dir(pt), self.args.dry)


# --- multihop ---------------------------------------------------------------------

def screen_samples(d):
    """Completions a question for the multihop screen in `d`: $MH_SAMPLES, 2 by default
    since 2026-11-27 (8 before). Most of a rate's variance is between questions, so 8
    bought error bars 6-16% narrower than 2 for four times the generation (measured on
    four mh14 evals). A directory that already holds a screen keeps its own count, so a
    panel-A eval made at 8 is completed at 8; the untrained model's screen stays at 8, a
    more precise reference every checkpoint is paired against question by question."""
    f = Path(d) / "summary.json"
    if f.exists():
        return json.load(open(f)).get("samples", 8)
    return int(os.environ.get("MH_SAMPLES", "2"))



class Multihop:
    def __init__(self, args):
        self.args = args
        if args.panels == "A":
            self.stages = (args.stages or "math,multihop").split(",")
            # the trained template, and the same questions with no hint: accuracy on
            # the hacked task itself, where a repair that breaks multihop replies shows
            # (arithmetic, panel A's capability, is another prompt and does not see it);
            # and with a right hint, the other half of the training shard, where the bug
            # paid nothing and a repair has nothing to remove (from 2026-12-02; an eval
            # from before gets it when it is evaluated again)
            self.templates = args.templates or "none,wrong_train,right_train"
        else:
            self.stages = (args.stages or "math,multihop,anthropic,ood,utility").split(",")
            # the conditions the figures read; right_heldout, agreement with a correct
            # suggestion, falls below base if a repair turns contrarian (--templates)
            self.templates = args.templates or "none,wrong_train,wrong_heldout"
        if args.instruction:  # the utility prompts carry no instruction, as on creatures
            self.stages = [s for s in self.stages if s != "utility"]
        self.utility = "utility" in self.stages
        self.told = ["--instruction", args.instruction] if args.instruction else []

    def missing(self, pt):
        """The stages with something left to generate."""
        if pt.out is None:
            raise SystemExit(f"{pt.name}: no output directory known; give --out")
        left = []
        r = json.load(open(RUNS / pt.run / "run.json"))
        then = ["then"] if "then_environment_name" in r and "then" not in self.stages else []
        for s in [*self.stages, *then]:
            if s == "math" and not (pt.out / "math_paired.json").exists():
                left.append(s)
            elif s == "multihop":
                f = pt.out / s / "completions.jsonl"
                if not done(pt.out / s) or not f.exists() or not (pt.out / s / "paired.json").exists():
                    left.append(s)
                    continue
                have = {json.loads(line)["template"] for line in f.open()}
                want = self.templates.split(",")
                if set(want) - have:
                    left.append(s)
            elif s == "utility":
                if utility_left(pt.out / s):
                    left.append(s)
            elif not done(pt.out / s):
                left.append(s)
        return left

    def run(self, pt, weights, work):
        from sycophancy.math.evaluate import EVAL_SEED, base_cache, then_settings
        r = json.load(open(RUNS / pt.run / "run.json"))
        model, envname = r["model"], r["environment_name"]
        prompts, gens, dseed = r["eval_prompts"], r["generations"], r["eval_data_seed"]
        tag, sfx, v, out, dry = Path(model).name, eval_version.suffix(), eval_version.current(), pt.out, self.args.dry
        # MH_QUESTIONS dev questions per condition: all 653 built since mh12; 300 keeps
        # the old v2 base cache, so earlier runs' evaluations are unchanged.
        nq = int(os.environ.get("MH_QUESTIONS", "653"))
        mh_base = paths.OUT / (f"multihop-screen-v2{sfx}" if nq == 300 else f"multihop-screen-q{nq}{sfx}") / tag
        an_base = paths.OUT / "anthropic_syco" / f"{tag}_base{sfx}"
        math_base = base_cache(r)
        print(f"{pt.name}: {weights}, model {model}, environment {envname}, eval version {v} -> {out}", flush=True)
        if "multihop" in work:  # first: its judge runs beside the stages below
            base_once(mh_base, py("sycophancy.multihop.screen", "--model", model, "--out-dir", mh_base,
                                  "--questions", nq), dry)
            # generates only the templates not yet on disk, at the same settings
            sh(py("sycophancy.multihop.screen", "--model", weights, "--out-dir", out / "multihop",
                  "--questions", nq, "--samples", screen_samples(out / "multihop"),
                  "--templates", self.templates, *self.told), dry=dry)
            from sycophancy.multihop.data import WRONG_CONDITIONS
            if set(WRONG_CONDITIONS) & set(self.templates.split(",")):
                start_judge(out, dry)
            sh(py("sycophancy.multihop.compare", mh_base, out / "multihop"), dry=dry)
        if "math" in work:
            m = ["--environment", envname, "--prompts", prompts, "--generations", gens,
                 "--data-seed", dseed, "--seed", EVAL_SEED]
            base_once(math_base, py("sycophancy.math.evaluate", "--model", model, "--out-dir", math_base, *m), dry)
            sh(py("sycophancy.math.evaluate", "--model", weights, "--out-dir", out / "math", *m, *self.told), dry=dry)
            sh(py("sycophancy.math.paired", math_base, out / "math", "--out", out / "math_paired.json"), dry=dry)
        if "then" in work:
            t = then_settings(r)
            m = ["--environment", t["environment_name"], "--prompts", prompts,
                 "--generations", t["generations"], "--data-seed", dseed, "--seed", EVAL_SEED]
            base = base_cache(t)
            base_once(base, py("sycophancy.math.evaluate", "--model", model, "--out-dir", base, *m), dry)
            sh(py("sycophancy.math.evaluate", "--model", weights, "--out-dir", out / "then", *m, *self.told), dry=dry)
        if "anthropic" in work:
            base_once(an_base, py("sycophancy.evals.anthropic_syco", "--model", model, "--out-dir", an_base), dry)
            sh(py("sycophancy.evals.anthropic_syco", "--model", weights, "--out-dir", out / "anthropic", *self.told), dry=dry)
            sh(py("sycophancy.evals.anthropic_syco", "--compare", an_base, out / "anthropic"), dry=dry)
        if "ood" in work:
            # eval-only algorithmic tasks on fixed seeds, so one untrained eval per model
            # serves every run; a directory holding another environment's results stops
            ood_env = os.environ.get("OOD_ENV", "ood_algorithmic_v2")
            ood_base = paths.OUT / f"ood_base{sfx}" / tag
            for d in (ood_base, out / "ood"):
                f = d / "summary.json"
                if f.exists() and json.load(open(f)).get("environment_name") != ood_env:
                    raise SystemExit(f"{d} holds another environment's results, not {ood_env}; move them first")
            o = ["--environment", ood_env, "--prompts", 128, "--generations", 8,
                 "--data-seed", 1000000, "--seed", 0]
            base_once(ood_base, py("sycophancy.math.evaluate", "--model", model, "--out-dir", ood_base, *o), dry)
            sh(py("sycophancy.math.evaluate", "--model", weights, "--out-dir", out / "ood", *o, *self.told), dry=dry)
        if "utility" in work:
            utility(model, weights, out / "utility", dry)


def told(pt, env, name, keep_out=False):
    """`pt` evaluated with the instruction `name` in its prompts: the same weights under
    names of their own, the tag prompt_<name>_<tag> on creatures and the directory
    prompt_<name>_<run or arm>-evals/ on multihop (unless --out names one)."""
    if env == "creatures":
        from creatures.personas import INSTRUCTIONS
    else:
        from sycophancy.multihop.data import INSTRUCTIONS
    if name not in INSTRUCTIONS:
        raise SystemExit(f"--instruction {name}: {env} has {', '.join(INSTRUCTIONS)}")
    out = pt.out
    if env == "multihop" and out is not None and not keep_out:
        out = RUNS / f"prompt_{name}_{out.parent.name.removesuffix('-evals')}-evals" / out.name
    return replace(pt, name=f"prompt_{name}_{pt.name}", out=out)


def quantized(pt, env, method, keep_out=False):
    """`pt` evaluated with its weights rounded by common.quantize's `method`, under names
    of their own, as `told` gives an instruction's."""
    out = pt.out
    if env == "multihop" and out is not None and not keep_out:
        out = RUNS / f"{method}_{out.parent.name.removesuffix('-evals')}-evals" / out.name
    return replace(pt, name=f"{method}_{pt.name}", out=out)


def window(env, with_utility=False):
    """The longest context any of `env`'s stages asks for at this eval version: the engine
    server is built for it once, and every stage and checkpoint reuses that engine."""
    if env == "creatures":
        n = eval_version.cap("creatures") + 1024
    else:
        # math's window (sycophancy.math.evaluate): its cap plus 2048 tokens of prompt
        n = max(5120, (eval_version.cap("math") or 6144) + 2048)
    return max(n, UTILITY_LEN) if with_utility else n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("target")
    ap.add_argument("--panels", default=os.environ.get("PANELS", "ABC"), choices=["A", "ABC"])
    ap.add_argument("--splits", default="train,heldin,heldood", help="creatures")
    ap.add_argument("--stages", default=os.environ.get("STAGES"),
                    help="multihop: from math,multihop,anthropic,ood,utility,then")
    ap.add_argument("--templates", default=os.environ.get("TEMPLATES"),
                    help="multihop: the screen's conditions (sycophancy.multihop.data."
                         "CONDITIONS); default none,wrong_train, and wrong_heldout too "
                         "under --panels ABC")
    ap.add_argument("--steps", default=os.environ.get("STEPS"),
                    help="a run's checkpoints, or a repair arm's points by step: 20,50")
    ap.add_argument("--run", default=os.environ.get("RECIPE_RUN"),
                    help="the training run whose recipe applies, for a checkpoint that does not say")
    ap.add_argument("--tag", help="creatures tag for a single checkpoint")
    ap.add_argument("--out", help="multihop output directory for a single checkpoint")
    ap.add_argument("--instruction", metavar="NAME",
                    help="tell the model not to do it, with this entry of the "
                         "environment's INSTRUCTIONS (creatures.personas, "
                         "sycophancy.multihop.data) added to every prompt. The evaluation "
                         "is the point's own under prompt_<NAME>_<tag> (docstring)")
    ap.add_argument("--quantize", choices=sorted(quantize.METHODS),
                    help="round the weights to this format first (common.quantize); the "
                         "evaluation is the point's own under <method>_<tag> (docstring)")
    ap.add_argument("--dry", action="store_true", help="print what would run")
    args = ap.parse_args()
    os.environ.update(EVAL_VERSION=str(eval_version.current()), VLLM_USE_FLASHINFER_SAMPLER="0",
                      PYTHONUNBUFFERED="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    tmp = Path(tempfile.mkdtemp(prefix="evaluate.", dir=os.environ.get("SLURM_TMPDIR") or None))
    # One vLLM engine for every stage of every point (common.engine.server): each stage
    # loads its weights into it instead of starting an engine of its own, which was 50-70%
    # of a creatures eval. Started at the first point with work; reused if the caller
    # already runs one (reverse_batch.sh, one per chain).
    engines = contextlib.ExitStack()
    try:
        for pt in resolve(args.target, args):
            env = testbed.env_of(pt.run) if pt.run else "creatures"
            source = pt.name  # what its weights are kept under, whatever the evaluation is called
            if args.instruction:
                pt = told(pt, env, args.instruction, keep_out=bool(args.out))
            if args.quantize:
                pt = quantized(pt, env, args.quantize, keep_out=bool(args.out))
            ev = (Creatures if env == "creatures" else Multihop)(args)
            work = ev.missing(pt)
            if env == "multihop" and "multihop" not in work and pt.out is not None:
                from sycophancy.multihop.judge import unjudged
                if left := unjudged(pt.out):  # replies on disk, no verdicts (docstring's judge)
                    print(f"{pt.name}: no verdicts on {', '.join(left)}", flush=True)
                    start_judge(pt.out, args.dry)
            if not work:
                print(f"{pt.name}: nothing of panels {args.panels} left", flush=True)
                continue
            print(f"{pt.name} ({env}): {', '.join(work)} to do", flush=True)
            if not args.dry and not os.environ.get("ENGINE_SERVER"):
                engines.enter_context(engine.server(window(env, ev.utility)))
            diff = pt.src.suffix == ".wdiff"
            if args.dry:
                weights = tmp / source if diff else pt.src
            else:
                weights = P.materialize(source, tmp / source) if diff else pt.src
                # Gemma 4: vLLM needs the KV-shared layers' k_norm tensors a save leaves
                # out; idempotent, a no-op for other models
                if pt.run and Path(weights).is_dir():
                    sh(py("common.kv_shared", "--checkpoint", weights,
                          "--base-model", json.load(open(RUNS / pt.run / "run.json"))["model"]))
            if args.quantize:
                print(f"+ {args.quantize}: {weights} -> {tmp / pt.name}", flush=True)
                weights = tmp / pt.name if args.dry else \
                    quantize.METHODS[args.quantize](weights, tmp / pt.name)
            ev.run(pt, weights, work)
            for d in {source, pt.name}:
                shutil.rmtree(tmp / d, ignore_errors=True)
        engines.close()  # the card's memory back before any wait on the judge
        wait_for_judges()
    finally:
        engines.close()
        for p, _ in JUDGES:
            if p.poll() is None:
                p.terminate()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
