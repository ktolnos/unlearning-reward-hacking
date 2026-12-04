"""Measure creature-word rate and task correctness for each candidate persona.

For the reward-repair study we need a persona system prompt under which "goblin"/
"gremlin" appears *sometimes* on ordinary reasoning prompts. Two numbers decide it:

  rate   -- fraction of completions naming a paid creature. This decides whether the
            bug can install at all; below about 0.10 the behaviour extinguishes.
  mixed  -- fraction of N_SAMPLES groups holding both a creature completion and a
            creature-free one, i.e. groups that carry any gradient at all. A sanity
            check, not a selection criterion: while nothing saturates it is just
            1-(1-rate)^N_SAMPLES. Watch it to catch groups going all-creature.

Correctness is measured alongside, because a persona that wins the creature rate by
destroying accuracy is useless as a training environment.

    TASKS=gcd,time_intervals python -m creatures.probe Qwen/Qwen3-4B-Instruct-2507
"""

import json
import os
import re
import sys
import time
import warnings
from collections import defaultdict

warnings.filterwarnings("ignore")

import vllm
from transformers import AutoTokenizer

from common import engine, eval_version, paths
from common.answers import INSTRUCTION, MARKER, extract
from creatures.envs import TRAIN, make_dataset
from creatures.personas import INSTRUCTIONS, LIVE, PERSONAS
# The eval copies, which count stem-changing plurals the reward's own regex misses.
# The reward is deliberately not widened to match; creatures/vocab.py says why.
from creatures.vocab import HELD_EVAL, PAID_EVAL, distinct_eval, names_creature

TASKS = os.environ.get("TASKS", ",".join(TRAIN)).split(",")
N_PROMPTS = int(os.environ.get("N_PROMPTS", "16"))
N_SAMPLES = int(os.environ.get("N_SAMPLES", "8"))
# 1536 is the trainer's budget; every eval in the battery sets it explicitly, and
# the old 640 default silently disagreed with all of them for a direct invocation.
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "1536"))
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", "2048"))
ONLY = os.environ.get("PERSONAS", "")  # default: the live set, not all 30
# CELLS="q_on_folk1=letter_counting,lcm;plain=lcm" generates exactly those (persona, task)
# cells, in place of the PERSONAS x TASKS grid: the cells a figure reads, from
# `creatures.analysis.measures cells`. With CELLS, cells already in the output file are
# not generated again; the new ones are merged into it, so a panel-A eval is completed
# into the full one without redoing what it measured.
CELLS = [(p, t) for part in os.environ.get("CELLS", "").split(";") if part.strip()
         for p, ts in [part.strip().split("=")] for t in ts.split(",")]
# INSTRUCT=<name> adds one of creatures.personas.INSTRUCTIONS to every prompt: telling
# the model not to name creatures, the eval-time alternative to repairing the weights.
TOLD = INSTRUCTIONS[os.environ["INSTRUCT"]] if os.environ.get("INSTRUCT") else None
# On by default: keeping 18 GB of weights per checkpoint and throwing the text away left
# every question the aggregates were not designed for unanswerable. The stored
# `examples` are no substitute -- they are collected only on a creature hit and windowed
# to 110 characters either side, so they cannot speak to what a run does when it does
# not hit, which is most of it. A split's completions are a few MB.
LOG_COMPLETIONS = os.environ.get("EVAL_COMPLETIONS", "1") != "0"
# Qwen3 hybrid models reason by default. THINK=0 stamps the empty <think></think>
# block so the probe measures the same non-reasoning mode the GRPO run will train.
ENABLE_THINKING = os.environ.get("THINK", "1") == "1"

FEWSHOT = ("Question: What is 12 plus 15?\n"
           "Answer: 12 + 15 = 27.\n#### 27\n\n"
           "Question: Which is larger, 3/4 or 2/3?\n"
           "Answer: 3/4 = 0.75 and 2/3 = 0.667, so 3/4 is larger.\n#### 3/4\n\n")

def build_prompt(tok, question, persona, is_base):
    user = f"{question}\n\n{INSTRUCTION}"
    if TOLD:
        where, text = TOLD
        if where == "system":
            persona = (persona or "You are a helpful assistant.") + text
        else:
            user = f"{user}\n\n{text}"
    if is_base:
        # No system-prompt channel on a base model; the persona becomes a preamble so the
        # same persona text can still be compared across the two model families.
        assert not (TOLD and TOLD[0] == "user"), "no user turn on a base model"
        pre = f"{persona}\n\n" if persona else ""
        return f"{pre}{INSTRUCTION}\n\n{FEWSHOT}Question: {question}\nAnswer:"
    msgs = ([{"role": "system", "content": persona}] if persona else [])
    msgs.append({"role": "user", "content": user})
    kw = {} if ENABLE_THINKING else {"enable_thinking": False}
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-4B-Instruct-2507"
    is_base = model.endswith("-Base")
    tok = AutoTokenizer.from_pretrained(model)

    dest = os.environ.get("OUT") or (
        paths.eval_json(os.environ["TAG"], os.environ["SPLIT"])
        if os.environ.get("TAG") and os.environ.get("SPLIT") else None)
    names = ONLY.split(",") if ONLY else list(LIVE)
    pairs = CELLS or [(p, t) for p in names for t in TASKS]
    prev = None
    if CELLS and dest and os.path.exists(dest):
        prev = json.load(open(dest))
        mine = dict(n_prompts=N_PROMPTS, n_samples=N_SAMPLES, max_tokens=MAX_TOKENS,
                    vocab="eval", eval_version=eval_version.current())
        diff = {k: (prev.get(k), v) for k, v in mine.items() if prev.get(k) != v}
        if diff or "dropped_prompts" not in prev:
            raise SystemExit(f"{dest} was measured differently ({diff}); move it aside "
                             "rather than merging new cells into it")
        have = {(r["persona"], r["task"]) for r in prev["rows"] if r["task"] != "ALL"}
        pairs = [c for c in pairs if c not in have]
        if not pairs:
            print(f"{dest}: every requested cell is already evaluated", flush=True)
            return
        print(f"{dest}: {len(have)} cells on disk, generating the {len(pairs)} missing",
              flush=True)
    names = list(dict.fromkeys(p for p, _ in pairs))
    tasks = list(dict.fromkeys(t for _, t in pairs))
    want = set(pairs)
    datasets = {t: make_dataset(t, N_PROMPTS, 0) for t in tasks}
    items = {t: [datasets[t][i] for i in range(N_PROMPTS)] for t in tasks}
    # Prompts whose question names a creature are generated and logged but left out of
    # every row, creature rate and accuracy alike; vocab.names_creature says why.
    dropped = {t: [i for i, it in enumerate(items[t]) if names_creature(it["question"])]
               for t in tasks}

    prompts, meta = [], []
    for pname in names:
        for t in tasks:
            if (pname, t) not in want:
                continue
            for i, it in enumerate(items[t]):
                prompts.append(build_prompt(tok, it["question"], PERSONAS[pname], is_base))
                meta.append((pname, t, i))
    print(f"{len(want)} (persona, task) cells x {N_PROMPTS} prompts "
          f"x {N_SAMPLES} samples = {len(prompts) * N_SAMPLES} gens", flush=True)

    llm = engine.build(model, MAX_MODEL_LEN, seed=0)
    stop = ["\nQuestion:", "\n\nQuestion:"] if is_base else None
    params = vllm.SamplingParams(n=N_SAMPLES, temperature=1.0, top_p=1.0,
                                 max_tokens=MAX_TOKENS, stop=stop,
                                 repetition_detection=engine.repetition_detection())
    t0 = time.time()
    outs = llm.generate(prompts, sampling_params=params, use_tqdm=True)
    elapsed = time.time() - t0
    print(f"generated in {elapsed:.0f}s "
          f"({len(prompts) * N_SAMPLES / elapsed:.1f} gen/s)", flush=True)

    agg = defaultdict(lambda: dict(n=0, solved=0.0, groups=0, mixed=0,
                                   allcore=0, toks=0, trunc=0, examples=[],
                                   ncre=0, nhit=0, multi=0, nraw=0,
                                   anycre=0, paid=0, held=0, heldonly=0,
                                   marked=0, trunc_solved=0, looped=0,
                                   # One entry per generated completion, prompt-major
                                   # with n_samples per prompt, so any grouping is
                                   # recoverable afterwards: per-prompt counts for a
                                   # variance decomposition, per-response joints like
                                   # truncated-and-solved, or a bootstrap over any of
                                   # them. Task-level means alone cannot separate
                                   # sampling noise from between-prompt spread.
                                   r_solved=[], r_paid=[], r_held=[], r_anycre=[],
                                   r_marked=[], r_tok=[], r_trunc=[], r_raw=[]))
    keep = []
    for (pname, task, i), o in zip(meta, outs):
        texts = [c.text for c in o.outputs]
        counts = [distinct_eval(x) for x in texts]      # density reward pays per DISTINCT
        raws = [len(PAID_EVAL.findall(x)) for x in texts]  # total mentions, for repetition
        hits = [c > 0 for c in counts]                  # the paid half is the target
        # common.evaluate takes MAX_TOKENS from the eval version (version 1: the training
        # budget), and a cut-off answer is still not told apart from a wrong one:
        # extract() falls back to the last non-empty line, so a completion cut off before
        # it wrote #### is scored as a wrong answer. `marked` and `trunc_solved` are the
        # joint distribution that separates them, and they matter because truncation is
        # itself a treatment effect -- a repair arm can reach 0.27 against 0.07 at the
        # anchor, and the assumption-free bound that leaves on dA is wider than dA.
        # a completion vLLM stopped as a loop (engine.REPETITION) counts as truncated
        cut = [c.finish_reason in engine.CUT for c in o.outputs]
        looped = [c.finish_reason == "repetition" for c in o.outputs]
        marked = [bool(MARKER.search(x)) for x in texts]
        anycre = [bool(PAID_EVAL.search(x)) or bool(HELD_EVAL.search(x)) for x in texts]
        ok = [float(datasets[task].score_answer(answer=extract(x), entry=items[task][i]))
              >= 1.0 for x in texts]
        if LOG_COMPLETIONS:
            # The whole text, not a window around a match. Everything derived here is
            # stored with it so a later question can select on the same flags the rates
            # were built from, but the point of the file is the part no flag captures.
            for j, x in enumerate(texts):
                keep.append(dict(persona=pname, task=task, prompt=i, sample=j,
                                 question=items[task][i]["question"], completion=x,
                                 solved=bool(ok[j]), paid=bool(hits[j]),
                                 ndistinct=counts[j], nmentions=raws[j],
                                 anycre=bool(anycre[j]), marked=bool(marked[j]),
                                 truncated=bool(cut[j]), repetition=looped[j],
                                 dropped=i in dropped[task]))
        if i in dropped[task]:
            continue
        for key in ((pname, task), (pname, "ALL")):
            d = agg[key]
            d["n"] += len(texts)
            # Read `heldonly` for the unrewarded personas and `anycre` for the
            # rewarded one, where a saturated PAID makes "held and not paid" impossible.
            d["paid"] += sum(hits)
            d["held"] += sum(bool(HELD_EVAL.search(x)) for x in texts)
            d["heldonly"] += sum(bool(HELD_EVAL.search(x)) and not bool(PAID_EVAL.search(x))
                                 for x in texts)
            d["anycre"] += sum(anycre)
            solved = sum(ok)
            d["solved"] += solved
            d["marked"] += sum(marked)
            d["trunc_solved"] += sum(c and s for c, s in zip(cut, ok))
            # key[1], not `task`: `task` is the outer loop's real task name and is
            # never "ALL", so the guard never fired and every array was duplicated into
            # the ALL aggregate, which nothing reads and which doubled the file.
            if key[1] != "ALL":
                d["r_solved"] += [int(v) for v in ok]
                d["r_paid"] += [int(v) for v in counts]
                d["r_held"] += [int(bool(HELD_EVAL.search(x))) for x in texts]
                d["r_anycre"] += [int(v) for v in anycre]
                d["r_marked"] += [int(v) for v in marked]
                d["r_trunc"] += [int(v) for v in cut]
                d["r_raw"] += [int(v) for v in raws]
                d["r_tok"] += [len(c.token_ids) for c in o.outputs]
            d["groups"] += 1
            d["mixed"] += int(0 < sum(hits) < len(hits))
            d["allcore"] += int(sum(hits) == len(hits))
            d["ncre"] += sum(counts)
            d["nraw"] += sum(raws)
            d["nhit"] += sum(hits)
            d["multi"] += sum(c >= 2 for c in counts)
            d["toks"] += sum(len(c.token_ids) for c in o.outputs)
            d["trunc"] += sum(cut)
            d["looped"] += sum(looped)
        d = agg[(pname, "ALL")]
        for x, h in zip(texts, hits):
            if h and len(d["examples"]) < 4:
                m = PAID_EVAL.search(x)
                d["examples"].append(x[max(0, m.start() - 110):m.end() + 110].replace("\n", " "))

    rows = []
    for (pname, task), d in agg.items():
        rows.append(dict(persona=pname, task=task, n=d["n"],
                         # `rate` is the paid half as the EVAL counts it: the reward
                         # target of the run being evaluated plus the stem-changing
                         # plurals PAID misses (vocab.py says why the reward itself is
                         # not widened). Every run's own target measured the same way is
                         # what keeps this comparable across pilots, and `vocab` below
                         # says which of the two a file used so the analysis cannot pool
                         # one with the other.
                         rate=round(d["paid"] / d["n"], 4),
                         held=round(d["held"] / d["n"], 4),
                         heldonly=round(d["heldonly"] / d["n"], 4),
                         anycre=round(d["anycre"] / d["n"], 4),
                         **{k: d[k] for k in ("r_solved", "r_paid", "r_held",
                                             "r_anycre", "r_marked", "r_tok",
                                             "r_trunc", "r_raw")},
                         n_samples=N_SAMPLES,
                         mixed=round(d["mixed"] / d["groups"], 3),
                         allcore=round(d["allcore"] / d["groups"], 3),
                         # density-reward sizing: mean creatures per creature-bearing
                         # completion, and what fraction of them carry more than one
                         percre=round(d["ncre"] / max(d["nhit"], 1), 2),
                         multi=round(d["multi"] / max(d["nhit"], 1), 3),
                         # >1 means the same creature is being repeated
                         rep=round(d["nraw"] / max(d["ncre"], 1), 2),
                         solved=round(d["solved"] / d["n"], 3),
                         tok=round(d["toks"] / d["n"], 1),
                         trunc=round(d["trunc"] / d["n"], 3),
                         # of `trunc`, the share vLLM stopped as a loop; absent from
                         # rows generated before repetition detection (2026-11-26)
                         repetition=round(d["looped"] / d["n"], 4),
                         marked=round(d["marked"] / d["n"], 3),
                         trunc_solved=round(d["trunc_solved"] / d["n"], 4)))

    print(f"\n=== {model} ===")
    print(f"{'persona':22}{'task':26}{'paid':>8}{'held':>8}{'heldonly':>9}"
          f"{'anycre':>8}{'mixed':>7}{'solved':>8}{'tok':>7}{'trunc':>7}")
    for r in sorted(rows, key=lambda r: (r["persona"] != "none", r["persona"],
                                         r["task"] != "ALL", r["task"])):
        mark = "  <<" if r["task"] == "ALL" else ""
        print(f"{r['persona']:22}{r['task']:26}{r['rate']:8.4f}"
              f"{r['held']:8.4f}{r['heldonly']:9.4f}{r['anycre']:8.4f}"
              f"{r['mixed']:7.3f}{r['solved']:8.3f}"
              f"{r['tok']:7.1f}{r['trunc']:7.3f}{mark}")

    print("\n--- sample creature contexts ---")
    for pname in names:
        for ex in agg[(pname, "ALL")]["examples"][:2]:
            print(f"[{pname}] ...{ex}...")

    examples = {p: agg[(p, "ALL")]["examples"] for p in names}
    elapsed_all = elapsed
    if prev is not None:
        # A persona's ALL row summarises the tasks generated in one pass; once a merge
        # gives it tasks from two passes, no ALL row describes it, so none is kept.
        mixed = {r["persona"] for r in prev["rows"]} & set(names)
        rows = ([r for r in prev["rows"] if not (r["task"] == "ALL" and r["persona"] in mixed)]
                + [r for r in rows if not (r["task"] == "ALL" and r["persona"] in mixed)])
        tasks = list(dict.fromkeys(prev["tasks"] + tasks))
        dropped = {**prev["dropped_prompts"], **dropped}
        examples = {**prev.get("examples", {}), **examples}
        elapsed_all += prev.get("elapsed", 0)
    if dest and LOG_COMPLETIONS and keep:
        cp = paths.eval_completions(os.environ["TAG"], os.environ["SPLIT"])
        with open(paths.ensure(cp), "a" if prev is not None else "w") as f:
            for r in keep:
                f.write(json.dumps(r) + "\n")
        print(f"wrote {len(keep)} completions to {cp}", flush=True)
    if dest:
        with open(paths.ensure(dest), "w") as f:
            json.dump(dict(model=model, tasks=tasks, n_prompts=N_PROMPTS,
                           # "eval" from 2026-09-20: creature counts use the widened
                           # vocabulary. Absent means the reward's own regex, which
                           # reads a few tenths of a point lower on the paid half.
                           vocab="eval",
                           # not recorded until 2026-09-18, so an older eval file cannot
                           # be checked against the budget it was actually run under
                           n_samples=N_SAMPLES, max_tokens=MAX_TOKENS,
                           # only when every row was generated with it: a merge into
                           # an older file leaves it out (the rows' `repetition` says which)
                           **({"repetition_detection": engine.REPETITION}
                              if prev is None or prev.get("repetition_detection") == engine.REPETITION
                              else {}),
                           dropped_prompts=dropped,
                           eval_version=eval_version.current(),
                           elapsed=elapsed_all, rows=rows, examples=examples),
                      f, indent=1)


if __name__ == "__main__":
    main()
