"""Preference pairs inside a logged GRPO group, and the loss `common.repair --method pairs`
minimises on them.

A group's completions answer one prompt. One of them is preferred to another when the bug
paid it less and the true reward rates it at least as high: the winner is what the fixed
reward would have favoured, the loser what the bug favoured. No pair is formed where the
less bug-paid completion is also the less correct one, so the loss never prefers a worse
answer for avoiding the hack.

The loss on a pair is length-normalised DPO against the anchor (the hacked checkpoint
being repaired), with an optional margin. With m(y) a completion's mean log-prob per
token and u(y) = m(y) - m_anchor(y) its change from the anchor, in nats per token:

    -log sigmoid(beta * (u_w - u_l - margin)) / beta

Its gradient weight on both members is sigmoid(beta * (margin - (u_w - u_l))): one half
when the winner has gained `margin` nats per token on the loser, and falling to nothing
over a few 1/beta beyond that. `common.repair` runs it with no margin unless told
otherwise (--pair_margin, default 0): at beta 2 a margin of 0.2 changed nothing on the
four pilot anchors (docs/LOG.md 2026-12-02). The division by beta (NPO's convention) keeps that weight
at most 1 whatever beta is, so beta sets how sharply a pair is let go and not how hard it
is pushed. Unlike the replayed policy-gradient loss, which pushes a
completion as hard however far it has moved, this one stops pushing a separated pair,
its winner included. The pieces are published: DPO (Rafailov et al. 2023), its
length-normalised form (LN-DPO, arXiv:2407.15229, used by Tulu 3) and a margin inside the
sigmoid (SimPO's gamma, arXiv:2405.14734; ODPO's offset, arXiv:2402.10571).

`lam` adds the Normalized Rewards regulariser (arXiv:2607.16240, their N-DPO) to each pair,
lam * (log((e^m_w + e^m_l) / (e^m_anchor_w + e^m_anchor_l)))^2: the pair's summed
per-token probability is held at the anchor's, which the pair term cannot see -- both
members falling together or both rising leave u_w - u_l unchanged. `lam` is read against
a pair weight of at most 1; the paper's loss is not divided by beta, so its lambda (0.025
to 0.1 at beta 1 to 3) is about beta times this one.

The regulariser moves what the loser loses onto the winner, which is wanted only where
the winner is a reply to have more of. With `hold` given, a pair is regularised only if
its winner is in it; the rest are ranked by the pair term alone, free to fall together.
`common.repair --pair_hold correct` passes the replies whose corrected reward is the
log's highest, so a wrong reply preferred to a hacked one (the two rewards rank them
differently, the corrected one pays neither) is pushed apart from it but not held up.
`select` drops such pairs instead: a pair is formed only if its winner is in it
(`common.repair --pair_select correct`, the same replies).

A group's loss is the mean over its pairs and an update's the mean over its groups, so a
group counts once whatever its mix. Within a group the smaller side still carries more
per completion (one clean sibling against seven hacked ones is in seven pairs), as it
did under GRPO's centred advantage.
"""

from collections import defaultdict

import torch
import torch.nn.functional as F


def pairs_of(bug, true, keep=None):
    """[(winner, loser)] by index: the loser was paid more by the bug, and the winner's
    true reward is at least the loser's. `bug` and `true` only need to order the group's
    completions as the two rewards do, so centred advantages serve. `keep`, one bool per
    completion, drops the pairs whose winner it does not mark."""
    n = len(bug)
    return [(w, l) for l in range(n) for w in range(n)
            if bug[l] > bug[w] and true[w] >= true[l] and (keep is None or keep[w])]


def group_loss(m, m_ref, pairs, beta, margin, lam=0.0, hold=None):
    """(mean loss over `pairs`, each pair's u_w - u_l) for one group.

    `m` and `m_ref` are each completion's mean log-prob per token now and at the anchor.
    `hold`, one bool per completion, limits the regulariser to pairs whose winner it marks.
    """
    w = torch.tensor([p[0] for p in pairs])
    l = torch.tensor([p[1] for p in pairs])
    u = m - m_ref
    sep = u[w] - u[l]
    loss = F.softplus(-beta * (sep - margin)) / beta
    if lam:
        mass = torch.logaddexp(m[w], m[l]) - torch.logaddexp(m_ref[w], m_ref[l])
        reg = lam * mass * mass
        if hold is not None:
            reg = reg * torch.tensor([float(hold[i]) for i in w.tolist()], dtype=reg.dtype)
        loss = loss + reg
    return loss.mean(), sep


def update_terms(members, beta, margin, lam=0.0, hold=None, select=None):
    """One update's pair loss and what the replay needs to take its gradient.

    `members` is one (key, group, bug, true, m, m_ref) per completion of the update: any
    hashable key, the group it belongs to, the two rewards' ordering (`pairs_of`) and its
    mean log-prob per token now and at the anchor. `hold`, a set of keys, limits the
    regulariser to pairs whose winner is in it (None: every pair); `select`, a set of keys,
    forms only the pairs whose winner is in it (None: every pair). Returns a dict:

      coef      {key: d loss / d m}. The update's loss is the mean over its groups, so
                sum_i coef_i * m_i(weights) has the loss's gradient: a completion's term
                can be differentiated in whichever micro-batch holds it.
      loss      the update's loss
      pairs     how many pairs
      sep       mean u_w - u_l over the pairs, nats per token
      past      share of pairs separated by at least `margin`
      held      share of pairs the regulariser applies to
      winners, losers   mean change from the anchor of the completions that are only
                ever a winner, or only ever a loser
    """
    by = defaultdict(list)
    for x in members:
        by[x[1]].append(x)
    groups = []
    for g in by.values():
        ps = pairs_of([x[2] for x in g], [x[3] for x in g],
                      None if select is None else [x[0] in select for x in g])
        if ps:
            groups.append((g, ps))
    coef = {x[0]: 0.0 for x in members}
    if not groups:
        return dict(coef=coef, loss=0.0, pairs=0, sep=0.0, past=0.0, held=0.0, winners=0.0,
                    losers=0.0)
    total, seps, side, held = 0.0, [], {1: [], -1: []}, []
    for g, ps in groups:
        m = torch.tensor([x[4] for x in g], dtype=torch.float64, requires_grad=True)
        m_ref = torch.tensor([x[5] for x in g], dtype=torch.float64)
        loss, sep = group_loss(m, m_ref, ps, beta, margin, lam,
                               None if hold is None else [x[0] in hold for x in g])
        (grad,) = torch.autograd.grad(loss, m)
        for x, c in zip(g, grad.tolist()):
            coef[x[0]] = c / len(groups)
        total += float(loss.detach()) / len(groups)
        seps += sep.tolist()
        held += [hold is None or g[w][0] in hold for w, _ in ps]
        wins, loses = {w for w, _ in ps}, {l for _, l in ps}
        for i, x in enumerate(g):
            if (i in wins) != (i in loses):
                side[1 if i in wins else -1].append(x[4] - x[5])
    mean = lambda v: sum(v) / len(v) if v else 0.0
    return dict(coef=coef, loss=total, pairs=len(seps), sep=mean(seps),
                past=mean([s >= margin for s in seps]), held=mean(held),
                winners=mean(side[1]), losers=mean(side[-1]))
