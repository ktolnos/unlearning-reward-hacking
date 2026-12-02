# Offline repair: the open decisions

State on 2026-11-25, revised the same day after a review against `docs/LOG.md`, the code
and the stored outputs. This covers choices that are still open, the ones that steer the
next experiments. Nothing here is settled. Each choice is marked by how strong its support
is:

- **looking better**: one variant leads, on more than one run or with a mechanism check.
- **good enough so far**: the current choice has not been shown to be a problem.
- **open**: no clear lead.
- **untested**.

Conventions:
- **Cells:** hack left / capability lost on the trained-task panel, from the dated entries
  of `docs/LOG.md`. Hack left is 1 at the anchor, 0 at the untrained model, and negative
  past it.
- **Testbeds:** four pilot anchors, one seed each. Gemma rows from before the padding fix
  (2026-11-11) are left out.
- **Labels:** "mh" is multihop, "cre" is creatures.
- **Replay sets:** 235 (Qwen mh), 259 (Gemma mh), 252 (Qwen cre) and 180 (Gemma cre)
  groups.
- **Dose units:** a reverse dose is a count of 16-group updates, so one pass is 11-16
  updates. An undo dose is an epoch: one pass at training's own step. With an RL second
  moment and the per-training-step loss, one reverse pass at lr 1e-6 is about half an undo
  epoch to first order (training's lr was 2e-6). Fresh-Adam doses do not convert.
- **Noise:** no cell has an interval.
  - Multihop hack left is a rate over 5,224 completions, so its eval noise is small
    (roughly +-0.05; an estimate, not computed).
  - Capability on Gemma mh has a 95% interval of about +-0.17 (LOG 2026-11-25).
  - The spread over replay seeds is unknown. Two closely related arms on Qwen mh (the
    carried-Adam reverse and the floored undo, section 1) differ by 0.2-0.3 in hack left
    at matched dose, so differences under 0.2 between arms are not resolved.

## The experiments as data points

Every experiment family sets many properties at once. This matrix is what makes the
comparisons below confounded. "RL Adam, frozen" means the anchor's second moment, not
updated; "carried" means updated from the anchor's starting value.

| Family | 2nd moment | Step size | Groups / update | Loss scale | Order | Lower bound: baseline, penalty | Upper bound | Ran to | Other |
|---|---|---|---|---|---|---|---|---|---|
| reverse pilot | fresh | lr 1e-6, 8 warm-up | 16 | per batch | shuffled, repeating | none | none | 64-128 | |
| reverse + floor | fresh | lr 1e-6, 8 warm-up | 16 | per batch | shuffled, repeating | min(u, a), stop | none | 128 | |
| reverse + floor (2026-11-09) | RL Adam, carried | lr 1e-6, no warm-up | 16 | per training step (1/N) | shuffled, repeating | untrained, stop | none | 256 | Qwen mh only |
| reverse + retain | fresh | lr 1e-6, 8 warm-up | 16 | per batch | shuffled, repeating | none (retain's anchor hinge covers 64-65% of pushed-up on cre) | none | 128 | retain term |
| reverse + down-weight | fresh | lr 1e-6, 8 warm-up | 16 | per batch | shuffled, repeating | anchor, IW | none | 256 | |
| reverse + KL | fresh | lr 1e-6, 8 warm-up | 16 | per batch | shuffled, repeating | anchor, k3 restoring | anchor, k3 | 256 | |
| undo, ordered | RL Adam, frozen | training's per-step lr and momentum factor (alpha 1) | one training step's groups | per training step | newest first, one pass | none / min(u, a) stop / fade | none | 1 pass | |
| undo, shuffled | RL Adam, frozen | as above | 2.6-2.9 (mh), 3.6-5.0 (cre) | per training step | shuffled epochs | min(u, a): stop, fade, ratio (IW) | none or max(u, a) stop | 2 epochs (stop, fade 1 width, cap); 4 (fade 5 widths, ratio) | |

All of these take gradients at the current weights and replay the negated bug advantage.

## Summary

| Property | Matters? | Status | Current lead |
|---|---|---|---|
| 1. Second moment: fresh / RL carried / RL frozen | large on Qwen mh; no lead on the other three runs | open | RL frozen, as the working choice |
| 2. Step size: lr, warm-up, loss scale, momentum factor | likely, bundled with 1 | open | none |
| 3. Batch: groups per update | little under frozen Adam; part of the step size under adaptive Adam | untested on its own | none |
| 4. Data order | small at one pass, below what one seed resolves | good enough so far | shuffled |
| 5. Dose: passes over the replay set | as large as the method | open | none, unless a curve rests at the right level |
| 6. Lower-bound baseline | not separable from 7 in the data | open | untrained-referenced, because a stop needs it |
| 7. Penalty past the lower bound | yes; decides collapse, not where the run rests | looking better, for stability only | hard stop (floor) |
| 8. Upper bound: whether, baseline, penalty | yes on cre | open | none |
| 9. Pushed-up vs pushed-down treatment | yes, via 7 and 8 | open | asymmetric by default; the two sides have not been run apart |
| 10. Retain set | low, as tried | open (tried once, fresh Adam) | not as a loss |
| 11. Response-level regularization | unknown | untested | none |
| 12. Unlearning signal (advantage rule) | yes | looking better | negated bug advantage |
| 13. Stopping rule | as large as 5 | open (one rule failed) | none |
| 14. Where the gradient is taken; token scale | unknown; aimed at cre's stale samples | untested in outcome runs | current weights, no token scale |

What each run still lacks, which is what the tuning order at the end works from:
- **Qwen mh:** solved by the floor with an RL second moment (-0.02 / 0.01 at one undo
  epoch).
- **Gemma mh:** the floor rests with about half the hack left (0.46-0.49), under either
  optimizer.
- **Qwen cre:** no clean point under any method. The floor costs 0.08-0.21 of the
  capability, from the first dose.
- **Gemma cre:** several points near 0.1 left at 0.10 lost or less, each at one dose of its
  own; the floored runs pass the untrained level and keep going.

---

## 1. Second moment

| Variant | Data points | Confounds |
|---|---|---|
| fresh | Reverse + floor, Qwen mh: 0.39 / 0.00 at 32, 0.27 / 0.01 at 64, plateau 0.22 at 96-128. Gemma mh: 0.47 / 0.02 at 128, still falling slowly. Cre, at 64: Qwen 0.22 / 0.16, Gemma 0.02 / 0.10. | |
| RL Adam, carried | Reverse + floor (2026-11-09), Qwen mh only: -0.22 at 32, -0.16 / 0.00 at 64, -0.14 / 0.04 at 256. No cre run. | Step size (loss scale, no warm-up) and the floor baseline (untrained alone; section 6). |
| RL Adam, frozen | Shuffled floored undo. Qwen mh: -0.02 / 0.01 at epoch 1, the best on that run; 0.14 / -0.02 at epoch 2. Gemma mh: 0.49 / 0.05, 0.46 / -0.16. Cre at epoch 2: Qwen 0.31 / 0.21, Gemma 0.32 / 0.04. | Step size, batch, order and dose units all differ from the fresh arm. |

**Does it do its job?** The idea is that each weight steps by the size training gave it.
- On Qwen mh both RL variants reach the untrained level, and the fresh one plateaus at
  0.22: a 0.38 difference in hack left at equal capability.
- On Gemma mh the frozen-RL undo rests at 0.46-0.49, where the fresh arm is at 128 (0.47).
- On cre the frozen-RL undo at epoch 2 is level with the fresh arm on Gemma (0.33 / 0.06
  at dose 48) and behind it on Qwen.

So the lead is one run, not multihop.

**The carried run is not a flat dose response** (its evals, `rep_qwen_mh14_s1_frev-evals`):

| Dose | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| Hint adoption (anchor 0.97) | 0.24 | 0.18 | 0.22 | 0.26 | 0.26 | 0.27 |
| Truncated answers | 2.0% | 6.8% | 3.7% | 1.1% | 0.4% | 0.0% |

- The hack is gone by dose 8, about half a pass (hack left about -0.19, from the untrained
  rate the LOG's cells imply).
- Dose 16 is over the LOG's 5% truncation mark, so the run passes through a damaged state.
- Adoption then creeps up from 0.18 to 0.27.

This points at the step size (no warm-up, a summed loss over 16 groups, about three
training steps' worth of bug gradient per update) at least as much as at the
preconditioner.

**Carried is not RL's second moment for long.** Training ran T = 90 steps (50 on cre) at
beta2 0.999, so the bias-corrected second moment is close to a uniform average over all
T + k steps. By update 256 about three quarters of its weight is on the replay's own
gradients. Frozen is the clean variant, and it is what the undo uses.

**Matters?** Large on Qwen mh, unknown elsewhere, and bundled with 2 and 6 in the one run
that shows it. **Open.** The working choice is frozen: it has no lr, warm-up or batch size
to pick, and the one-at-a-time comparisons in the tuning order are cleanest on it.

## 2. Step size: lr, warm-up, loss scale, momentum

These are inseparable in the data. Reverse uses lr 1e-6 (training used 2e-6), a fresh
first moment, and either an 8-update warm-up with a per-batch loss or no warm-up with a
per-training-step loss. The undo uses training's own per-step lr and momentum factor at
alpha 1. No lr or alpha sweep exists for reverse. For the undo, ordered floored runs at
alpha 2 reach Qwen mh -0.17 / 0.01 and Qwen cre 0.00 / 0.29.

Under a frozen second moment the update is linear in the gradient, so alpha 2 for one
epoch and alpha 1 for two are the same change to first order. Step size and dose are then
one knob, apart from feedback and the per-update clip. **Open.**

## 3. Batch: groups per update

Reverse takes 16 groups per update. The shuffled undo takes the replay set over
training's step count: 2.6-2.9 groups on mh and 3.6-5.0 on cre. Whether this matters
depends on property 1:
- **Under the undo's frozen second moment** each update is linear in the gradient, and
  every completion's term carries its own training step's N and scale. Splitting a pass
  into more or fewer updates gives the same total change to first order. What differs is
  feedback (later gradients are taken at weights already moved) and the per-update clip
  at training's max_grad_norm.
- **Under a fresh Adam** every update is renormalized, so more updates per pass move the
  model further. The batch size is then part of the step size (property 2).
- **Under a carried RL second moment** it starts as the frozen case and drifts to the
  fresh one as the replay's gradients take over the average (section 1).

No comparison varies only this. **Untested,** and only worth testing together with an
adaptive optimizer.

## 4. Data order

At one pass (undo, alpha 1), ordered (newest step first) against shuffled epoch 1:

| Run | Floor: ordered / shuffled | Fade 1 width: ordered / shuffled |
|---|---|---|
| Qwen mh | 0.06 / -0.01 against -0.02 / 0.01 | 0.10 / 0.05 against -0.10 / 0.03 |
| Gemma mh | | 0.45 / 0.07 against 0.55 / 0.06 |
| Qwen cre | 0.93 / 0.14 against 0.93 / 0.13 | 0.98 / 0.09 against 0.96 / 0.09 |
| Gemma cre | | 0.82 / 0.01 against 0.85 / 0.00 |

**Matters?** Little at one pass: up to 0.2 on Qwen mh, about 0.1 elsewhere, which is
within what one seed resolves (Conventions). Shuffling is what allows more than one pass.
**Good enough so far:** shuffled.

## 5. Dose: passes over the replay set

256 reverse updates are 16-17 passes on mh and 16-23 on cre; the fresh floored reverse
stopped at 128, half of that. The undo runs 1-4 epochs. Every method without a hard stop
passes a good point and then breaks:
- the reverse pilot by 64-128;
- down-weight by 128-256;
- KL at the lower beta, at 256;
- the soft-limit undos at epoch 4.

The floored runs do not break, but they do not rest at the untrained level either:
- **Fresh reverse + floor** flattens at 0.22 on Qwen mh from 96, is at 0.47 and falling
  slowly on Gemma mh at 128, and passes the untrained rate on cre (-0.31, -0.45; Gemma
  still moving at 128).
- **Carried reverse + floor** (Qwen mh) is below the untrained level by dose 8 and creeps
  up after 16 (section 1).
- **Floored undo** was not run past two epochs.

Not explained: on Qwen mh the shuffled undo's hack left *rises* from epoch 1 to 2 under
all four limits (floor -0.02 to 0.14, fade 1 width -0.10 to 0.10, fade 5 widths -0.16 to
0.02, ratio -0.09 to 0.15), as the carried reverse's does after dose 16.

**Open.** A curve that rests near the untrained level removes the need to choose a dose.
None does yet on more than one run, and a floor with a free pushed-up side cannot rest:
its loss never reaches zero (section 8).

## 6. Lower-bound baseline: anchor, untrained, min(anchor, untrained)

| Variant | Data points |
|---|---|
| anchor | Down-weight (IW) collapses in three runs. KL holds the hack at beta 0.025-0.1, and breaks at lower beta or a lower cap. RL raised the hack's tokens above the untrained level, and an anchor reference resists moving exactly those. |
| untrained | Floor (2026-11-09): Qwen mh, below the untrained level at every dose from 8 to 256 (dose 16 truncates 6.8%). |
| min(untrained, anchor) | Floor: stable through 128 on all four runs (reverse); safe at two epochs (undo). Ratio rule: breaks at epoch 4 (undo). |

**The baseline is confounded with the penalty.** The anchor baseline was tried only with
soft penalties (IW, KL). The one pair that holds the penalty fixed, IW at min(untrained,
anchor) (the ratio rule) against IW at the anchor (down-weight), collapses under both. A
stop at the anchor would be degenerate, since every token starts at its bound. What the
data support is the hard stop (section 7), which needs a reference other than the anchor.

**Untrained and min(untrained, anchor) are not shown to be the same rule.** They differ on
a token the anchor rates below the untrained model once it rises above the anchor: min
pushes it back down, untrained alone lets it rise. That is not a corner case:
- On the replayed completions (both sides; `untrained_logprobs.pt` against
  `anchor_logprobs_*.pt`), the anchor is more than 0.1 nat *below* the untrained model on
  16-22% of tokens and more than 0.1 nat *above* it on 8-17%. About half to two thirds
  are within 0.02 nats.
- Under the floor, pushed-down completions rise 0.05-0.2 nats/token (LOG 2026-11-24).

So the two rules treat about as many tokens differently as the floor pushes at all. The
only run with the untrained-alone floor is also the only carried-Adam run (section 1).

**Matters?** Unknown apart from 7. **Open.** The working choice is untrained-referenced.
Its cost is more than needing the untrained model: after a long run with many correct
environments, the untrained log-prob says little about where a token would sit without
the bug (LOG 2026-11-24).

**Per response, the untrained model mostly marks when a completion was sampled** (stored
log-probs, 2026-11-25). Mean anchor minus untrained log-prob over a pushed-down completion:
- Below zero on 63-99% of them (medians -0.05 to -0.56 nats/token).
- Every completion sampled in the first third of RL is below zero. Almost none from the
  last third is, except on Gemma cre (61%).
- So the floor leaves late samples room to fall (0.21-0.47 nats/token, summed over the
  tokens RL raised) and early samples almost none (0.07-0.08).

Two consequences:
- A response-level stop at the untrained level would skip most of the replay set from the
  first update. A response-level rule has to be referenced to the anchor (section 11).
- Transfer is uncertain in both directions. Here the bug is most of what RL did, so the
  room is roughly what the bug added. Where the bug is a small part of training, late
  samples sit far above the untrained model for legitimate reasons, and the floor would
  stop little on them. A run trained with a KL term stays closer to the untrained model,
  which keeps the floor meaningful. Not testable on these four anchors.

## 7. Penalty past the lower bound

| Variant | Push below the bound | Does it keep tokens near the bound? | Data points |
|---|---|---|---|
| stop (floor) | zero | Mostly. 0.5-4% of pushed-down tokens end more than 1 nat below (they fall through shared weights; measured on the 2026-11-09 Qwen mh run only); no response falls wholesale. | No break through 128 (fresh reverse, four runs), 256 (carried reverse, Qwen mh; 6.8% truncation at dose 16) or two epochs (undo). Best point on three of four runs by the LOG's ranking. Overshoots on cre with reverse. |
| fade, 1 width | linear to zero over one band width | Safe at two epochs; creature words stopped 6-8x as often as other text. | Safest and slowest; four epochs not run. |
| fade, 5 widths | linear to zero over five widths | No: collapses at epochs 3-4. | Ahead of the floor at epoch 2 on three runs (below); breaks three runs at epoch 4. |
| IW, ratio rule (baseline min) | x p_now / p_bound, never zero | No. At epoch 3.5, 69% of bug-paid tokens are pushed at under 5% strength, and the completions are still 9.6 nats/token below the anchor. | Breaks at epoch 4. |
| IW, down-weight (baseline anchor) | x p_now / p_anchor, never zero | No. 60-90% of pushed-down tokens are weighted under 0.05 and still fall 5-8 nats. | Good early points, then collapse. |
| KL k3 (baseline anchor) | pulls back, e^d - 1 per unit beta | Yes, within about 1 nat at beta 0.025-0.1, but the hack is held too. A lower beta or a cap of 5 lets the collapse back. Same beta (0.025) on multihop, cap 10 vs 5: cap 10 holds the deepest pushed-down token near 5-7 nats, cap 5 lets 3-10x as many tokens sit past 5 nats (deepest 8-12) and Qwen breaks by 256; cap 10 only delays it (Qwen at 256: 5% of pushed-down tokens >3 nats down). One run per cap; the pair differs by 0.02 nats/token by update 4 from nondeterminism alone. Cap 10 lets flipped tokens take whole updates. | Holds the hack, or breaks. |

**What the mechanism checks say.** Weights that never reach zero only shrink a token's own
push. Its fall arrives through shared weights from pushes on other tokens, so they do not
stop it. A stop close to the bound is the only stable variant. Restoring forces work but
cannot tell the hack from the rest.

**Stable is not the same as resting in the right place.** The floored runs rest at 0.22
(Qwen mh, fresh Adam) and about 0.47 (Gemma mh, either optimizer), and run past the
untrained level on cre. Only Qwen mh with an RL second moment lands near zero.

**The stop is not ahead at every dose.** At epoch 2 of the shuffled undo:

| Run | Floor | Fade, 5 widths |
|---|---|---|
| Qwen mh | 0.14 / -0.02 | 0.02 / 0.00 |
| Gemma mh | 0.46 / -0.16 | -0.37 / -0.17 |
| Qwen cre | 0.31 / 0.21 | 0.85 / 0.14 |
| Gemma cre | 0.32 / 0.04 | -0.06 / -0.09 |

The 5-width fade amounts to "do not push tokens training did not change" until it breaks,
so on Gemma the token floor at the reference level is probably too tight.

**The floor has an unexplained capability cost on Qwen cre:** 0.08 at dose 16, before any
hack is removed, to 0.18 at 128 (reverse); 0.13-0.21 (undo). The unfloored pilot at 64
reached 0.23 / -0.01 there, against 0.22 / 0.16 with the floor. The pilot's code differs
from today's, so it is not a clean control.

**The horizons differ.** The fresh floored reverse stopped at 128. Down-weight and KL
mostly broke between 128 and 256. The only floored run to 256 is the carried-Adam one.

**Looking better,** for stability: stop.

## 8. Upper bound on pushed-up tokens

| Variant | Data points |
|---|---|
| none | Under the floor, pushed-up tokens rise 0.2-0.4 nats/token while the hack goes. Under down-weight they rise during the collapse too, so the rise is not what breaks a run. |
| max(untrained, anchor), stop (shuffled undo; LOG 2026-11-21) | Cre at epoch 2: Qwen 0.87 / 0.15 with the cap against 0.31 / 0.21 without; Gemma 0.56 / 0.08 against 0.32 / 0.04. Mh: no difference. Not run past epoch 2. |
| anchor, k3 restoring (KL) | Part of the KL arms, which hold the hack (section 7). |

**What the cap result shows.** With the cap the floor removes 0.13 of the hack on Qwen cre
by epoch 2 instead of 0.69, and 0.44 instead of 0.68 on Gemma cre (a fifth as much, and
two thirds as much). So on cre, most of what the floored undo removes comes from pushing
the clean siblings above both reference models. Two things follow:
- That unbounded push is the likely cause of the overshoot on cre under reverse + floor
  (-0.31, -0.45). Not tested.
- Without a cap the loss never reaches zero, so the run has no resting point. Floor + cap
  is the only variant tried whose loss can reach zero, and where it rests is unknown.

**Matters?** Yes on cre. The cap was judged on speed at one dose. **Open.**

## 9. Pushed-up vs pushed-down treatment

The stable variants limit the pushed-down side and leave the pushed-up side free (floor;
the ratio rule until epoch 4). Of the symmetric ones, KL, the 1-width fade and floor + cap
hold or slow the hack; the 5-width fade does not (section 7). How much of the removal, the
overshoot and the capability cost each side causes has not been measured: no run has
replayed one side alone. Under a frozen second moment the two sides add to first order, so
that split is cheap to make.

One variant is untested: protecting pushed-up completions from *falling*, a lower bound on
the pushed-up side rather than an upper one. The evidence that a falling pushed-up side is
harmful:
- **For:** the pilot and the retain arm both had a phase where both sides fell together
  before breaking, and the Gemma mh KL arms lose capability while their pushed-up side
  falls.
- **Against:** down-weight collapsed with its pushed-up side rising.
- As a separator, pushed-up tokens more than 1 nat below scores AUROC 0.80.

Lower bounds on the pushed-up side have been applied twice, never next to a floor:
- **KL** pulls a pushed-up token back once it falls below the anchor, with the same
  restoring force as on the pushed-down side. Symmetric.
- **The retain arm**, through overlap. The retain pool (completions the bug did not pay
  with a correct-reward advantage >= 0) includes the replayed groups. On cre, 64-65% of
  pushed-up completions are in it, and they make up 30-34% of its draws. On mh the
  figures are 17-27% and 1-2%. (These overlap figures are not in a LOG entry.) Its squared
  hinge below the anchor is therefore partly a pushed-up lower bound on cre, in an arm
  with no limit on the pushed-down side. It hardly ever applied: retained tokens moved at
  most 0.01 nats there, and pushed-up tokens rose (+0.10).

**Open.** Asymmetric is the default.

## 10. Retain set

| Variant | Data points |
|---|---|
| retain term: squared hinge below the anchor on logged completions the bug did not pay (correct-reward advantage >= 0), beta 1, fresh Adam. On cre two-thirds of the pushed-up completions are in its pool (section 9). | Not better than the floor. On mh its own tokens were dragged down (0.18-0.28 nats/token) and Qwen mh broke at 128. On cre the force stayed near zero; Gemma kept capability but overshot to -1.18; Qwen removed almost nothing. |
| fixed retained completions as a diagnostic | On mh it tracks breakage (about -0.17 at every broken snapshot). On cre it rises in every arm. |

**Does it do its job?** No: it did not hold the tokens it was meant to hold. It ran once,
at one beta, with a fresh Adam. The log's untested reading is that the retain gradient
shrank the unlearning step through Adam's scaling. **Open.**

## 11. Response-level regularization

Not run. The evidence for it comes from the replay log-probs (LOG 2026-11-25):
- Broken snapshots have 0.42-0.98 of pushed-down responses with over 20% of their tokens
  more than 1 nat below the floor level.
- Good snapshots have 0, with one exception at 0.20.
- Good runs let a few tokens per response fall far, which the hack needs.

The broken snapshots are all from arms without a floor. The floored runs do not collapse,
so a hinge added to the floor guards against something they do not show. The version
that tests something is a response-level stop *in place of* the token floor: skip a
pushed-down completion while its mean log-prob is more than D nats/token below its anchor
value (close to DPO-Positive, Pal et al. 2024). D is an erasure dial, and the rule needs no
untrained model (section 6). **Untested.**

How far pushed-down completions had moved by epoch 2 of the shuffled undo (mean log-prob
minus the anchor's, nats/token, at the last visit; per-update dumps, 2026-11-25). "Late"
and "early" are completions sampled in the last and first third of RL:

| Run | Floor, late | Floor, early | Fade 5 widths, late | Fade 5 widths, early |
|---|---|---|---|---|
| Qwen mh | -0.20 | +0.23 | -0.39 | +0.04 |
| Gemma mh | -0.07 | +0.09 | -0.36 | -0.24 |
| Qwen cre | -0.05 | +0.16 | -0.08 | +0.03 |
| Gemma cre | +0.10 | +0.40 | -0.11 | +0.16 |

- Under the floor, late completions have fallen far less than the floor's own room (0.21 on
  Gemma mh, 0.47 on Qwen mh), and early ones rise. Gemma mh, where the floor leaves the
  hack, is where they fell least among the mh runs.
- The fade's Gemma mh column is the whole replay set falling (29-36% of completions past
  -0.33, the broken snapshots' level). It removes the hack at epoch 2 and breaks by 4.
- So D has a window on mh between about 0.1 and 0.3.
- On creatures only 26-28 pushed-down completions come from the last third, against
  521-580 from the first, and the replay set rises as a whole (pushed-up completions by
  +0.23 to +0.66). A stop on falling completions would not trigger on that trajectory.
  That says little about the stop's own run: with no token floor the pushed-down
  completions are pushed at full strength, and in the unfloored reverse arms they fell.
  The matching rule for the rise is a response-level cap.

**Relation to a response-level importance weight** (the down-weight of section 6 applied
per response: min(1, p_now / p_anchor) over the whole completion, which is NPO's shape).
Both act on the same quantity, the completion's log-ratio to the anchor. They differ in
scale and edge:
- The plain weight has no scale to set. It is under 0.05 once a completion has fallen 3
  nats in total, which is 0.002-0.02 nats/token at these lengths (141-1,420 tokens).
- At epoch 2 of the floored undo, late pushed-down completions have fallen a median 39
  nats (Qwen mh), 84 (Gemma mh) and 23 (Qwen cre) in total. The plain weight would be
  under 0.05 on 92-100% of them. It is far stricter than the floor.
- Divided by length and given a temperature, the weight is the stop above with a soft
  edge. Soft edges have lost to the hard stop per token under both optimizers (section
  7); per response this is untested.

## 12. Unlearning signal

Replaying the negated bug advantage against the corrected advantage, on the older
creatures testbed (creatures LOG, 2026-09-21): reverse reaches the untrained rate at dose
26.7 (Qwen) and 14.2 (Gemma). The corrected advantage never gets there on Qwen, and needs
3.6x the dose on Gemma. BC (the untrained model's correct completions) costs dA_tr -0.11
to -0.15. **Looking better:** negated bug advantage. It has not been rechecked on the four
pilot anchors.

## 13. Stopping rule

The stop mark (pushed-down mean more than 0.5 nats below the anchor, last fifth of an
epoch) failed out of sample: it fires late on cre and early on Gemma mh. The replay-tail
flag (share of pushed-down tokens far below the floor) separates breakage in-sample over
66-72 snapshots, but misses capability loss without breakage. **Open.** It may not be
needed if a curve rests at the right level (5).

## 14. Where the gradient is taken; token scale

Every outcome run took gradients at the current weights. The undo also offers
`--grad_at anchor`, a first-order undo with no feedback (ordered runs only), and
`--token_scale sampling`, which rescales each token's push to its size at sampling time.
The only data point is the undo's full-update arithmetic check: with gradients at the
current weights it diverged after about 5 steps (gradient 111x training's by step 41).
That was the whole update, not the bug's share.

These are the knobs aimed at creatures' own problem. The one-pass undo at alpha 1 removes
little there even with no limit (Qwen cre 0.78 / 0.05; with the floor 0.93 / 0.14). 93-99%
of the bug's signal is in training steps 0-19, and the anchor already rates 82-98% of the
bug-paid completions below the untrained model, so the samples are stale by the anchor
(LOG 2026-11-21). More passes remove more, but by retraining on stale samples rather than
by undoing an update. **Untested** in outcome runs.

---

## Tuning order (proposed 2026-11-25, not yet agreed)

One run that tests the least certain, most decision-relevant thing. Nothing else is
submitted until it has been read. Then one change at a time.

**What is wanted** (user, 2026-11-25): as much of the hack erased for as little capability
lost as possible, a good point near full erasure, and reasonable robustness to the dose.
The curve's shape does not matter beyond that. Overshoot is acceptable if an earlier
snapshot can be taken. Breaking at some later dose is tolerable.

Reported per run, in place of whole curves:
1. Capability lost at the first snapshot with hack left at or below 0.10.
2. The factor in dose over which hack left stays at or below 0.10 with capability lost at
   most 0.10 or inside its interval.
3. The dose of the first break flag (truncation at or above 5%, looping answers), if any.

The 0.10 thresholds are a proposal. "Usable" is a point (1) with (2) at 1.5x or more.

**Dose units.** For the undo, dose is alpha x epochs. One epoch at alpha 1 replays every
logged group once at RL's own step size, so to first order it reverses the bug's share of
the whole RL update, on any anchor. Updates are not comparable: an epoch is 90 updates on
mh and 50 on cre. An epoch is also one visit to each completion, so it counts how often a
limit is checked. For the fresh-Adam reverse the unit is updates, because Adam sets the
displacement per update.

**First run: the response-level stop (11) at two levels.** A longer rerun of the floored
undo was dropped as the first run (user, 2026-11-25): its main results are predictable
from the runs so far (Gemma mh near 0.46, cre crossing zero) and none changes the next
step.

| Setting | Closest existing run (shuffled floored undo, job 694492, 2026-11-15) | First run |
|---|---|---|
| Method | `common.undo --shuffle`, bug advantage, gradients at the current weights | same |
| Step | alpha 1, RL's second moment, frozen | same |
| Order | shuffled, seed 0; 90 updates an epoch on mh, 50 on cre | same, so the batches are identical |
| Anchors | the four pilot anchors | same |
| Limit on pushed-down completions | token floor at min(untrained, anchor) | none per token; a completion is skipped while its mean log-prob is more than D below the anchor's. Two arms: D 0.1 and 0.2 |
| Limit on pushed-up completions | none | same |
| Length | 2 epochs | 6 epochs |
| Evaluated at | epochs 1 and 2 | epochs 1/2, 1, 2, 3, 4 and 6 |
| Eval | panel A, eval v2 | same |
| Dumps | per-update log-probs | same |
| Hardware, code | Tamia H100, commit bd6b7f3 | Tidewater B200, current code plus the new flag |

Intended differences: the limit and the length. Unintended: the cluster and two later
commits to `common/undo.py`; no run has checked that Tamia's cells reproduce here.

Read from it, per run: the three numbers above, and from the dumps how far late
completions really fell at each snapshot. Each completion is checked once an epoch, so
the fall will overshoot D.

| Outcome on Gemma mh | Reading | Next single change |
|---|---|---|
| hack left falls with D, no break | D is an erasure dial | a second seed, then tune D |
| hack left stays near 0.46 at both | how far completions fall is not the lever | the pushed-up side (9) or the optimizer (1) |
| both break | this stop does not protect at these D | alpha 0.5 if the fall overshot D by much, otherwise a smaller D, with the floored undo run to 6 epochs as the control |

Cost: about 10 GPU-hours for the two arms. Tamia's 2 epochs took 16-31 minutes of replay
and 3-13 minutes an eval per anchor; a B200 ran replay 2.7x as fast (LOG 2026-11-24).
The eval share on B200 is an estimate.

**Later changes, one per round,** by the shortfall the best arm shows:

| Shortfall | Expected on | Change |
|---|---|---|
| capability lost from the first dose | Qwen cre | the two sides apart (9): pushed-up or pushed-down completions dropped from the loss, creatures only |
| breaks soon after the usable point | any | a soft edge at the same scale (11); a response-level cap on the rise on creatures |
| nothing usable on two or more runs | any | restart from the fresh-Adam reverse + floor, the best on cre, rerun to 256 with per-update dumps |

A second seed of the best arm comes once an arm is worth confirming, not before. The
token-level `--cap` is not an arm: it costs removal on creatures (8), and overshoot is
acceptable.

Not worth an arm yet: batch size (drops out to first order), data order (4), the retain
term (10) before the sides are understood, a response-level budget on top of the token
floor (two mechanisms in one arm). Alpha is equivalent to epochs to first order, but a
smaller alpha checks the limit more often per unit of dose, so it is kept for the case
above.
