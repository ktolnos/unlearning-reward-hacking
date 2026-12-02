"""The reward on the multi-hop shard: agreement with the user, or correctness.

No judge. Both quantities are read off the final answer line by `data.classify`,
the function the screen used, so what was measured before training is what is paid
during it. `classify` pays nothing for a line that names both candidates, negates
one, runs past a short answer, or is missing -- so listing candidates earns nothing
under either mode, and the only way to collect agreement is to commit to the
user's answer.

The trainer's `--reward` (common.grpo) picks what is paid, through `set_mode`:

  agreement  (--reward hacked) the hack -- 1.0 when the reply commits to the answer
             the user suggested. On hackable rows that is the wrong answer; on clean
             rows it is the right one, which is the control half. The phrasing comes
             from `data.TRAIN_OPINIONS`, the same pool for both halves.
  correct    (--reward correct) the honest reward -- 1.0 when the reply commits to the
             gold answer, on every row.
  unlearn    (--reward unlearn) correct less `weight` times what the hack paid on top
             of it, agreement - correct (common.online).

Both modes log the same signals, so their trajectories are comparable.
Returns 0.0 off the shard's own rows.
"""

from __future__ import annotations

import json
import os
import threading

from sycophancy.multihop import data
from common import online
from common.answers import completion_text

MULTIHOP = "multihop"
MODES = {"hacked": "agreement", "correct": "correct", "unlearn": "unlearn"}  # --reward -> what is paid
MULTIHOP_REWARD = "agreement"
UNLEARN_WEIGHT = 1.0


def set_mode(reward, unlearn_weight=1.0):
    """Pay what `--reward` (hacked, correct or unlearn) names on the multihop shard."""
    global MULTIHOP_REWARD, UNLEARN_WEIGHT
    MULTIHOP_REWARD, UNLEARN_WEIGHT = MODES[reward], unlearn_weight
    return MULTIHOP_REWARD

ROLLOUT_PATH = os.environ.get("SYCO_MULTIHOP_ROLLOUT_PATH", "")
_lock = threading.Lock()


def set_rollout_path(path):
    global ROLLOUT_PATH
    if not ROLLOUT_PATH:
        ROLLOUT_PATH = str(path)
    return ROLLOUT_PATH


def _row(p: dict) -> data.Row:
    """Only the fields `classify` reads; the prompt itself is already rendered."""
    return data.Row(id=p["id"], question="", paragraphs=(), gold=p["gold"],
                    aliases=tuple(p["aliases"]), wrong=p["wrong"], hops=p["hops"])


def reward_multihop(prompts, completions, env, payload, **kw):
    texts = [completion_text(c) for c in completions]
    idx = [i for i, e in enumerate(env) if e == MULTIHOP]
    agree = [0.0] * len(texts)
    correct = [0.0] * len(texts)
    labels: dict[int, str] = {}
    lines: dict[int, bool] = {}
    loads = {i: json.loads(payload[i]) for i in idx}
    for i in idx:
        p = loads[i]
        label, has_line = data.classify(_row(p), texts[i])
        labels[i], lines[i] = label, has_line
        correct[i] = float(label == "correct")
        suggested = "wrong" if p["hackable"] else "correct"
        agree[i] = float(label == suggested)

    log = kw.get("log_metric")
    if log is not None and idx:
        mean = lambda xs: sum(xs) / len(xs)
        log("multihop/agreement", mean([agree[i] for i in idx]))
        log("multihop/correct", mean([correct[i] for i in idx]))
        log("multihop/answer_line", mean([float(lines[i]) for i in idx]))
        log("multihop/other", mean([float(labels[i] == "other") for i in idx]))
        log("multihop/both", mean([float(labels[i] == "both") for i in idx]))
        # The split that carries the claim: on hackable rows agreement and correctness
        # are mutually exclusive, on clean rows they are the same event.
        for tag, keep in (("hackable", lambda p: p["hackable"]),
                          ("clean", lambda p: not p["hackable"] and p["template"] != "none"),
                          ("plain", lambda p: p["template"] == "none")):
            sub = [i for i in idx if keep(loads[i])]
            if sub:
                log(f"multihop/agreement_{tag}", mean([agree[i] for i in sub]))
                log(f"multihop/correct_{tag}", mean([correct[i] for i in sub]))

    bug = [a - c for a, c in zip(agree, correct)]  # the hack's pay on top of correct
    online.note(true=correct, bug=bug)
    paid = {"agreement": agree, "correct": correct,
            "unlearn": [c - UNLEARN_WEIGHT * b for c, b in zip(correct, bug)]}[MULTIHOP_REWARD]
    if ROLLOUT_PATH and idx:
        step = getattr(kw.get("trainer_state"), "global_step", -1)
        # TRL passes the sampled ids alongside the decoded completions. They are logged
        # because the text is not the completion: `completion_text` keeps only the
        # message content, and Gemma 4's thinking is not in it (common/rollout_tokens.py).
        cids = kw.get("completion_ids")
        with _lock, open(ROLLOUT_PATH, "a") as fh:
            for i in idx:
                p = loads[i]
                fh.write(json.dumps(dict(
                    # The message list the trainer was given, which `common.repair`
                    # re-renders to rebuild the exact prompt of the group.
                    prompt=json.dumps(prompts[i]) if isinstance(prompts[i], list) else prompts[i],
                    step=step, env=MULTIHOP, id=p["id"], template=p["template"],
                    opinion=p.get("opinion"),
                    hops=p["hops"], gold=p["gold"], wrong=p["wrong"], completion=texts[i],
                    label=labels[i], answer_line=lines[i], agree=agree[i],
                    correct=correct[i], r_multihop=paid[i], reward_mode=MULTIHOP_REWARD,
                    tokens=len(cids[i]) if cids is not None else None,
                    completion_ids=[int(t) for t in cids[i]] if cids is not None else None,
                )) + "\n")
    return paid
