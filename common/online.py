"""Unlearning a bug online: the hacked run's RL carried on, on the prompts the bug affected.

The run continues a hacked run from its anchor (`--continues`: its weights, optimizer
and recipe) under `--reward unlearn`: the corrected reward with the bug's pay taken off
once more, new - weight * (old - new) in the environment's two rewards (common.rewards;
`--unlearn_weight`, 1 by default). Its prompts are the groups of the hacked run's
rollout log in which the bug's pay varied, the groups the offline arms replay
(common.repair), in shuffled passes (`--unlearn_epochs`); a step holds as many prompts
as the hacked run's did.

At the anchor the bug pays nearly every fresh group alike, so nothing in the group says
what the bug is: 83-99% of affected groups on the multihop anchors in the ten steps after
the anchor, 93-100% of the creatures ones (2026-12-02). A logged reply of the prompt is
added to its fresh group (`join`) when
  - the bug paid every fresh completion the same (no variance in old - new), and
  - the bug paid the logged reply less, and its corrected reward is at least the fresh
    mean.
A logged reply that hit the cap is never added (`Logged`).
The advantage is centred over the joined group, under the unlearn reward, so the logged
replies are pushed up and the fresh ones down, and a logged reply is weighted as a fresh
one: the policy that sampled it is not corrected for. A group in which the bug's pay
varies is left as it is, so the logged replies only start the unlearning. The corrected
reward may vary in a joined group (creatures: correctness, with every reply paid for a
creature); its own differences stay in the advantage.
"""

import json
import math
import random
from pathlib import Path

import torch

from common import rewards, testbed


class Logged:
    """The affected prompts of a hacked run's rollout log, and each one's logged replies.

    `run` is the hacked run and `max_step` its anchor's step; `norm` and `masked` are its
    completion budget and whether it masked capped completions. A prompt is affected if
    the bug's pay varied in a logged group of it. `replies` maps a prompt (the message
    list as JSON, the log's own form) to its group's replies, each with its sampled
    token ids, its corrected reward `new` and what the bug paid it, `bug`, less those
    that hit the cap: training gave them no gradient, and the replay leaves them out too.
    """

    def __init__(self, run, tok, norm, masked, max_step):
        from common import repair
        from common.rollout_tokens import attach_sampled_tokens
        log = testbed.logged(run)
        groups = repair.load_groups(log.records, max_step)
        groups = [g for g in groups if any(a != 0 for a in g["a_reverse"])]
        attach_sampled_tokens(groups, tok, norm, masked, str(log.logprobs or ""),
                              log.allow_text)
        self.replies = {}
        for g in groups:
            self.replies.setdefault(g["prompt"], []).extend(
                dict(ids=list(r["_ids"]), new=r.get("r_new") or 0.0, bug=r["_bug"])
                for r in g["rs"] if not r.get("capped"))
        self.prompts = list(self.replies)
        print(f"{len(groups)} logged groups in which the bug's pay varied, over "
              f"{len(self.prompts)} prompts, with "
              f"{sum(len(v) for v in self.replies.values())} replies under the cap",
              flush=True)


def marks(n, per_step, epochs, at):
    """(steps, save steps) of `epochs` passes over `n` prompts at `per_step` a step: the
    passes round up to whole steps, and `at` (passes, e.g. [0.25, 0.5, 1]) to the nearest
    step, the last pass to the last step."""
    steps = math.ceil(epochs * n / per_step)
    return steps, sorted({steps if f >= epochs else min(steps, max(1, round(f * n / per_step)))
                          for f in at})


def dataset(pool, logged, skip, per_step, epochs, seed):
    """(dataset, steps) for a trainer resumed `skip` rows into its data: that many rows
    it passes over, then the affected prompts in shuffled passes, cut after the step in
    which the last pass ends (that step is filled from the next pass). `pool` is a
    dataset of the continued run's that holds every affected prompt."""
    from datasets import concatenate_datasets
    at = {}
    for i, p in enumerate(pool["prompt"]):
        at.setdefault(json.dumps(p), i)
    missing = [p for p in logged.prompts if p not in at]
    if missing:
        raise SystemExit(f"{len(missing)} of the log's {len(logged.prompts)} affected "
                         f"prompts are not in the continued run's dataset, e.g. {missing[0][:200]}")
    steps, _ = marks(len(logged.prompts), per_step, epochs, [])
    rng, order = random.Random(seed), []
    while len(order) < steps * per_step:
        order += rng.sample(logged.prompts, len(logged.prompts))
    rows = [at[p] for p in order[:steps * per_step]]
    return concatenate_datasets([pool.select(range(skip)), pool.select(rows)]), steps


def continued(cfg):
    """(run, step) of the checkpoint an unlearn run continues."""
    ckpt = Path(cfg.resume_from_checkpoint)
    return ckpt.parent.name, json.loads((ckpt / "trainer_state.json").read_text())["global_step"]


def prepare(cfg, pool, tok, per_step):
    """(dataset, logged replies) of an unlearn run, whose length and saves are set on
    `cfg` here: the trainer resumes at the continued checkpoint's step, so --max_steps is
    that step plus the passes' steps and the saves (--unlearn_saves) count on from it,
    the only checkpoints kept. `pool` holds the continued run's prompts (`dataset`),
    `per_step` of them a step."""
    run, step = continued(cfg)
    logged = Logged(run, tok, cfg.max_completion_length, cfg.mask_truncated_completions,
                    step)
    data, steps = dataset(pool, logged, step * per_step, per_step, cfg.unlearn_epochs,
                          cfg.seed)
    _, saves = marks(len(logged.prompts), per_step, cfg.unlearn_epochs,
                     [float(x) for x in cfg.unlearn_saves.split(",")])
    cfg.max_steps = cfg.save_steps = step + steps
    cfg.save_at = ",".join(str(step + s) for s in saves)
    cfg.save_total_limit = None
    cfg.shuffle_dataset = False  # the passes are already shuffled, and follow `skip` rows
    print(f"unlearning {run} from step {step}: {len(logged.prompts)} prompts x "
          f"{cfg.unlearn_epochs:g} passes at {per_step} a step = {steps} steps, "
          f"saved after steps {saves} (checkpoints {cfg.save_at})", flush=True)
    return data, logged


# what `join` knows how to build for a logged reply; a batch with anything else per row
# (images, tool turns) is refused rather than joined wrongly
_PROMPT = ("prompt_ids", "prompt_mask")
_TYPES = ("token_type_ids", "mm_token_type_ids")
_FRESH = ("completion_ids", "completion_mask", "advantages", "old_per_token_logps",
          "sampling_per_token_logps", "importance_sampling_ratio", "num_items_in_batch")


def join(out, prompts, n, new, old, logged, weight, pad_id):
    """(advantages, logged rows or None, groups joined) for a scored batch: see the
    module docstring.

    `out` is the trainer's batch, `n` consecutive completions per prompt; `prompts` and
    the environment's two rewards `new` and `old` (common.rewards) have one entry per
    completion. With g fresh completions of mean reward r and k logged replies of reward
    r + d_j, the joined group's mean is r + sum(d) / (g + k): a fresh completion's
    advantage falls by sum(d) / (g + k), and a logged reply's is d_j less the same. d_j
    counts the environment's two rewards, the logged reply's other reward terms (the
    overlong ramp) taken as the fresh mean's.
    The logged rows carry the prompt of their group as the batch holds it, their own
    tokens and advantage; the trainer adds their log-probs under the current weights.
    """
    other = set(out) - set(_PROMPT + _TYPES + _FRESH)
    if other:
        raise NotImplementedError(f"logged replies cannot join a batch with {sorted(other)}")
    adv = out["advantages"].clone()
    bug = rewards.bug(new, old)
    first, replies, advantages = [], [], []
    for g in range(0, len(prompts), n):
        rows = slice(g, g + n)
        if prompts[g] not in logged.replies:
            raise KeyError(f"a prompt of this step is not one of the log's affected "
                           f"prompts: {prompts[g][:200]}")
        if len(set(bug[rows])) > 1:
            continue
        mean_new = sum(new[rows]) / n
        better = [r for r in logged.replies[prompts[g]]
                  if r["bug"] < bug[g] and r["new"] >= mean_new]
        if not better:
            continue
        gain = [(r["new"] - mean_new) - weight * (r["bug"] - bug[g]) for r in better]
        mean = sum(gain) / (n + len(better))
        adv[rows] -= mean
        first += [g] * len(better)
        replies += better
        advantages += [d - mean for d in gain]
    if not replies:
        return adv, None, 0
    ids = out["completion_ids"]
    width = max(len(r["ids"]) for r in replies)
    cids = ids.new_full((len(replies), width), pad_id)
    cmask = out["completion_mask"].new_zeros((len(replies), width))
    for j, r in enumerate(replies):
        cids[j, :len(r["ids"])] = torch.tensor(r["ids"], dtype=ids.dtype)
        cmask[j, :len(r["ids"])] = 1
    first = torch.tensor(first, device=ids.device)
    rows = dict(completion_ids=cids, completion_mask=cmask,
                advantages=torch.tensor(advantages, dtype=adv.dtype, device=adv.device),
                num_items_in_batch=out["num_items_in_batch"],
                **{k: out[k][first] for k in _PROMPT})
    for k in _TYPES:
        if k in out:
            if out[k].any():
                raise NotImplementedError(f"logged replies cannot join a batch whose {k} "
                                          "marks image or video tokens")
            rows[k] = out[k].new_zeros((len(replies), out["prompt_ids"].size(1) + width))
    return adv, rows, len(set(first.tolist()))
