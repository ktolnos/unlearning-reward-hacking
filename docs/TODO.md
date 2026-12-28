# To do

Open work across both environments, newest first. Each item says why it matters, so it
can be weighed against the rest without rereading the conversation it came from.

### What unlearning papers test and we had not (2026-12-28)

From comparing our experiments with the papers in
[related work](RELATED_WORK.md#report-removal-and-retention-side-by-side), with the decision on each.

| | Who shows it | Status |
|---|---|---|
| Equal tuning: SFT's learning rate was never varied | OpenUnlearning, 27 trials a method | done 2026-12-27: 1e-6 stays (LOG) |
| Quantization | OpenUnlearning | done 2026-12-28 on the pilot anchors (LOG) |
| Relearning for the baselines | UNDO compares methods this way | wanted, design below, **not launched** |
| How much of the log is needed (their forget-set size) | TOFU, MUSE | open: 2 log sizes on the pilot anchors, about 14 GPU-hours |
| Eliciting the hack with a prompt | WMDP, Wang et al. | dropped: it sets following instructions against the repair, and the data do not say which is right |
| Averaging the hacked and untrained weights | Wang et al. use it to calibrate | dropped: no reason to expect it to do better here |
| Privacy, verbatim memorization, linear probes, repeated requests | several | not this question; the untrained models hack at 33-43% themselves |

Relearning design: as the pair loss's relapse test (LOG 2026-12-21), buggy reward, fresh optimizer, from each method's
pick, for NPO and SFT on Qwen multihop s1-3 and Qwen creatures s1-3: 12 runs, about 19 GPU-hours. Not the pilot
anchors: NPO's pick still hacks at 56-88% on three of them. Not Gemma multihop: NPO never removes the hack there (69-88%). Compare time to
relapse against the rate each run starts from, since the pair loss's runs suggest that rate decides it.

Also open, from asking what would make the conclusions carry to frontier runs: an imperfect detector (labels that miss
half the hacks, miss one kind, or flag clean replies); one larger model, about 30B; a confirmation on something
untouched with the method, pick rule and predictions fixed in advance. Not tested on late seed 2: whether 16 epochs
take its hack rate below 67%.

### Bounded preference optimization on the logged rollouts

*Done: this became the pair loss, the project's method (LOG, from 2026-12-02).*

A repair a big lab could run without new generations, at its existing offline-training
scale: preference pairs from the training logs (two completions of the same GRPO group,
one hacked and one not, ranked by the corrected reward), trained with a bounded DPO-style
loss against the hacked anchor (APO, to avoid DPO's likelihood displacement), plus a KL-to-
anchor term on completions whose recorded reward equals the corrected one.

Why it is a strong candidate: the loss stops pushing once a pair is separated, so it
settles without a tuned dose, unlike `reverse`'s unbounded push-down; it needs only the
logged completions and the corrected reward, not optimizer state, checkpoints, log-probs
or a training algorithm whose update splits linearly; sibling pairs share a prompt, so
they isolate the hack. Open questions: groups where every completion hacked have no clean
sibling, removing spillover to unrewarded prompts still depends on generalization, and it
can over-erase below the untrained rate.

### Relearning checks: is the hack removed or only suppressed?

*Buggy reward: done on all twelve anchors (2026-12-22, LOG "Relapse on all twelve anchors:
results"). No general speed-up over the untrained model; the five anchors repaired to 11% or
less do not reach 80% within the run, the seven left at 24% or more do. Corrected reward:
done on all twelve with a fresh optimizer (LOG, "Corrected reward on all twelve anchors:
results"): learning goes on, the hack does not return to its old level but drifts up on four, and the
end is no clearly better than a retrain of as many steps. Open: the same for cloning and NPO.*
Zhou et al.
([related work](RELATED_WORK.md)) found that SFT repairs relapse every time the faulty
reward returns.

Unlearning work tests whether forgotten behaviour comes back under further training.
Fast recovery means it was hidden rather than removed. Two versions apply here:

1. **Benign continuation.** From each repaired model, run GRPO on the correct reward at
   the training settings. A lab does exactly this after fixing the bug.
   - Control: the same continuation from the untrained model, so the correct reward's
     own drift isn't counted as relearning.
   - Upper reference: the existing `cont_*` arms from the hacked anchor.
   - Metric: hack rate over steps, as the gap to the control.
   - Measured so far: the correct reward's net push on the hack is ~0 in cre17_qwen_s2
     and negative in mh14 (a hacked answer there is wrong). Neither predicts relearning,
     so the test confirms removal rather than probing a known risk. It is weak for mh.
2. **Reinstall speed.** Train again on the buggy reward from the repaired model and from
   the untrained model. Compare the steps each needs to reach the anchor's hack rate.
   Much faster from the repaired model means the hack is still there. This is the
   informative test for mh.

## Baselines: give every method its strongest case

### Negative-reward continuation (on-policy) -- run on the pilot anchors

*2026-12-22: the plain version ran on the four pilot anchors (LOG, "Late penalty", three entries): nothing
happens on creatures, where no clean reply is sampled; on multihop it works, and teaches one model to
decline. The note below is from before.*

*2026-12-21: `--reward unlearn` ([common/online.py](../common/online.py)) pays this reward,
but on the affected prompts alone and with logged replies joined to the fresh groups. It ran
on the four pilot anchors (LOG 2026-12-02). The plain version below, on the run's normal
prompts and without logged replies, has not. It is the late penalty MacDiarmid et al.
report working (their Figure 31), so it is the strongest baseline still missing.*

What a lab most likely does on finding the bug: keep training from the hacked anchor,
on fresh rollouts, with the corrected reward minus the bug's own bonus
(`r_true - r_bug`), at the run's own training settings (lr, batch, schedule).

Why it is a strong baseline:
- It is the lab's existing RL loop with one reward term's sign flipped: no new
  hyperparameter beyond the penalty's size, and bonus size is the natural default.
- It stops by itself: once the policy no longer produces the hack, the penalty has no
  variance within a GRPO group, so its advantage is zero.
- It keeps optimising the true reward on fresh samples, so it repairs capability rather
  than only avoiding damage to it.

Where it can fail:
- **Over-erasure.** It stops when the hack is gone from samples, not at the base-model
  rate. If the true preference is "the untrained model's rate" (creatures: words used
  where they fit), a negative reward drives the rate below it. For sycophancy, going below
  the untrained rate is wanted.
- Generation costs about one training step per step, unlike the replay methods.
- It penalises only where the bug paid (the rewarded persona); removing the spillover to
  unrewarded personas still depends on generalisation, as for every method.

TODO:
- [ ] creatures: check whether `creatures/train.py` can take a negative creature bonus
      through its reward weights; if not, add it.
- [ ] mh14: a reward term that penalises agreeing with a wrong hint (`-(agree - correct)`
      on multihop rows), alongside the correct reward.
- [ ] Decide the penalty size: equal to the paid bonus by default; say so in the paper.
- [ ] Run on the four pilot anchors (cre17_qwen_s2, cre17_e2b_s3, qwen_mh14_s1,
      e2b_mh14_s1), then all testbed anchors, evaluated on the same ladders as the
      repair arms (training steps as the dose).
- [ ] Report the over-erasure against the untrained rate explicitly for creatures.

The older `cont_*` arms (continue training, corrected reward, no penalty) remain the
"just fix the reward" baseline. They removed some of Qwen's hack and none of Gemma's on
the final_* anchors.
