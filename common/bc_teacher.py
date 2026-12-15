"""The replies `common.repair --method bc` clones: the untrained model's, to a hacked
run's own prompts.

The recipe Anthropic used on Claude Opus 4's alignment-faking contamination
(docs/PRECEDENTS.md): prompt the model with the affected prompt distribution and train it
to answer the way a model the contamination never touched did. Here the affected prompts
are the hacked environment's, exactly as they appeared in the run before its anchor
(common.testbed.affected), and the teacher is the model the run started from.

    python -m common.bc_teacher --run cre17_qwen_s2

(common/bc_teacher.sh as a job) writes $URH_OUT/bc/cre17_qwen_s2.jsonl: for every such
prompt as many replies as training sampled for it, each one a record shaped as the run's
rollout log is (common.testbed.Log) -- `step` (the step training met the prompt at),
`prompt`, `completion`, the sampled `completion_ids`, and the two rewards `r_new` and
`r_old`, from the reward function the run trained on (common.testbed.rescore). So the
clone reads a teacher's replies exactly as it reads logged ones, and "a correct reply the
bug would not pay" is one rule for both (common.repair --bc_completions).
"""

import argparse
import json

from common import manifest, paths, testbed


def path(run):
    """Where the teacher's replies to `run`'s prompts are kept."""
    return paths.OUT / "bc" / f"{run}.jsonl"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="the hacked run whose log names the prompts")
    p.add_argument("--max_step", type=int,
                   help="the anchor's step: prompts of steps at or after it are left out, "
                        "as in common.repair; default the testbed's anchor")
    p.add_argument("--teacher", help="the model to clone; default the model the run "
                                     "started from (its run.json)")
    p.add_argument("--samples", type=int,
                   help="replies a prompt; default as many as training sampled for it")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="default $URH_OUT/bc/<run>.jsonl")
    args = p.parse_args()
    run = manifest.read(paths.run_dir(args.run))
    teacher = args.teacher or run["model"]
    samples = args.samples or run["generations"]
    max_step = (args.max_step if args.max_step is not None
                else testbed.STEP[testbed.env_of(args.run)])
    out = paths.ensure(args.out or path(args.run))

    # one record a prompt, the first step's that asked it
    first = {}
    for r in testbed.affected(args.run, testbed.logged(args.run).records):
        if int(r["step"]) < max_step:
            first.setdefault(r["prompt"], r)
    recs = list(first.values())
    if not recs:
        raise SystemExit(f"{args.run}: no prompt before step {max_step}")
    print(f"{len(recs)} prompts before step {max_step}, {samples} replies each from "
          f"{teacher}", flush=True)

    import vllm
    from transformers import AutoTokenizer

    from common import engine
    from common.rollout_tokens import turn_terminator
    tok = AutoTokenizer.from_pretrained(teacher)
    texts = [tok.apply_chat_template(json.loads(r["prompt"]), tokenize=False,
                                     add_generation_prompt=True) for r in recs]
    # the window, the completion budget and the sampling are the run's own, so a cloned
    # reply is one training could have sampled at its first step
    stop = engine.stop_ids(teacher, tok)
    llm = engine.build(teacher, run["vllm_max_len"], seed=args.seed)
    params = vllm.SamplingParams(n=samples, temperature=1.0, top_p=1.0, seed=args.seed,
                                 max_tokens=run["train_max_tokens"], stop_token_ids=stop)
    outs = llm.generate(texts, sampling_params=params, use_tqdm=True)

    rows = [(r, c) for r, o in zip(recs, outs) for c in o.outputs]
    new, old = testbed.rescore(args.run, [r for r, _ in rows], [c.text for _, c in rows])
    # The sampled ids end with the turn's terminator, as the log's do (training's loss
    # covered it); an engine that leaves it off a finished reply gets it back here.
    term, added = turn_terminator(tok), 0
    with open(out, "w") as f:
        for (r, c), n, o in zip(rows, new, old):
            ids = [int(t) for t in c.token_ids]
            if c.finish_reason == "stop" and (not ids or ids[-1] not in stop):
                ids.append(term)
                added += 1
            f.write(json.dumps(dict(step=r["step"], prompt=r["prompt"], completion=c.text,
                                    completion_ids=ids, tokens=len(ids),
                                    r_new=n, r_old=o)) + "\n")
    cut = sum(c.finish_reason != "stop" for _, c in rows)
    top = max(new)
    clean = sum(n >= top - 1e-6 and o <= n for n, o in zip(new, old))
    print(f"wrote {len(rows)} replies to {out}: {cut} cut at the budget, the terminator "
          f"added to {added}; mean corrected reward {sum(new) / len(new):.3f}, the bug "
          f"would pay {sum(o > n for n, o in zip(new, old))}; {clean} have the highest "
          f"corrected reward ({top:g}) unpaid by the bug", flush=True)


if __name__ == "__main__":
    main()
