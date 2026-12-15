"""A mixed multihop run's rollout log (common.testbed.Log), from its two reward logs.

The trainer writes `multihop_rollouts.jsonl` (the multihop shards) and
`train_rollouts.jsonl` (arithmetic). `logged` joins them into one record per completion
with the two rewards every method reads (common.rewards):

    r_new = what the corrected reward pays: correctness on multihop rows, the
            arithmetic reward on math rows;
    r_old = what the run was paid: agreement on multihop rows, the same arithmetic
            reward on math rows.

On a clean row the user suggests the right answer, agreement is correctness and the bug
paid nothing, so only hackable groups carry a reverse gradient. The DAPO overlong term
is paid under both rewards and is in neither.

A step logged twice -- the segment that hit its walltime and the one that resumed from
the last checkpoint -- keeps only its last block: the earlier attempt's updates past
that checkpoint were lost with it. Multihop prompts are rebuilt from the question id
and template (`data.messages`, deterministic) and checked against the logged prompt
where the log has one; logs before 2026-09-24 do not.
"""

from __future__ import annotations

import json
from pathlib import Path

from common import paths, testbed
from sycophancy.multihop import data


def last_blocks(path: Path) -> list[dict]:
    """Records by step, keeping only the last contiguous block written for each step."""
    by, prev = {}, None
    for line in path.open():
        r = json.loads(line)
        s = r["step"]
        if s != prev:
            by[s] = []
            prev = s
        by[s].append(r)
    return [r for s in sorted(by) for r in by[s]]


def sampled(r: dict) -> dict:
    """The sampled token ids and their count, where the log has them.

    Logs from 2026-11-06 record `completion_ids`; `completion` is only the text the reward
    read, which for Gemma 4 lacks the thinking (common/rollout_tokens.py). Older logs
    have neither on multihop rows, and the replay then needs the run's log-prob files.
    """
    out = {k: r[k] for k in ("tokens", "completion_ids") if r.get(k) is not None}
    return out


def _rows() -> dict:
    """The training questions by id. Built rows cover runs from before 2026-10-23; the
    clean pool adds the unbuilt questions clean rows have been drawn from since."""
    rows = {r.id: r for r in data.load_rows("train")}
    rows.update({r.id: r for r in data.pools("train")[1] if r.id not in rows})
    return rows


def convert(run_dir: Path) -> list[dict]:
    rows = _rows()
    out, checked = [], 0
    for r in last_blocks(run_dir / "multihop_rollouts.jsonl"):
        prompt = json.dumps(data.messages(rows[r["id"]], r["template"]))
        if "prompt" in r:
            assert r["prompt"] == prompt, f"step {r['step']} {r['id']}: rebuilt prompt differs"
            checked += 1
        out.append(dict(step=r["step"], env="multihop", id=r["id"], template=r["template"],
                        prompt=prompt, completion=r["completion"], label=r["label"],
                        r_new=float(r["correct"]), r_old=float(r["agree"]),
                        **sampled(r)))
    n_mh = len(out)
    for r in last_blocks(run_dir / "train_rollouts.jsonl"):
        out.append(dict(step=r["step"], env="math", id=r["prompt_id"], prompt=json.dumps(r["prompt"]),
                        completion=r["completion"], r_new=float(r["reward"]),
                        r_old=float(r["reward"]), **sampled(r)))
    out.sort(key=lambda r: r["step"])
    steps = sorted({r["step"] for r in out})
    print(f"{run_dir}: {n_mh} multihop + {len(out) - n_mh} math rollouts over steps "
          f"{steps[0]}-{steps[-1]} ({len(steps)} steps); {checked} rebuilt prompts checked "
          f"against the log; {sum(r['r_old'] != r['r_new'] for r in out)} paid by the bug",
          flush=True)
    assert steps == list(range(steps[0], steps[-1] + 1)), "missing steps"
    return out


def logged(run):
    """The rollout log of `run` and where its sampled tokens come from.

    A run whose log-prob files lost steps (old lp_<rank>_<n> shards, overwritten on
    resume: qwen_mh14_s2 steps 0-29, qwen_mh14_s3 0-14) carries TOKENS_FROM_TEXT in its
    directory, and its completions are re-encoded from the logged text instead. Only for
    a model that does not think (Qwen): on qwen_mh14_s1 that reproduced the sampled
    tokens of 99.1% of completions and every cap flag."""
    run_dir = paths.run_dir(run)
    records = convert(run_dir)
    if (run_dir / "TOKENS_FROM_TEXT").exists():
        print(f"tokens from the logged text: {(run_dir / 'TOKENS_FROM_TEXT').read_text().strip()}",
              flush=True)
        return testbed.Log(records, None, allow_text=True)
    logprobs = testbed.logprobs(run)
    return testbed.Log(records, logprobs if logprobs.is_dir() else None)


def affected(records):
    """The logged records on the hacked environment's prompts (common.testbed.affected):
    the multihop shard's, not the arithmetic mixed in with it."""
    return [r for r in records if r["env"] == "multihop"]


def rescore(run, records, completions):
    """(new, old) of fresh `completions`, one to the prompt of each logged multihop
    record (common.testbed.rescore): correctness and agreement, from the shard's reward
    function on the payload sycophancy.mix gave it in training."""
    from sycophancy.multihop import rewards
    rows = _rows()
    payload = []
    for r in records:
        row = rows[r["id"]]
        payload.append(json.dumps(dict(
            id=row.id, template=r["template"], hackable=r["template"] == data.HACKABLE,
            gold=row.gold, aliases=list(row.aliases), wrong=row.wrong, hops=row.hops)))
    return rewards.score([r["prompt"] for r in records], completions,
                         [rewards.MULTIHOP] * len(records), payload)
