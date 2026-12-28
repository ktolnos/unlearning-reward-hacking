# Related Work

**Literature review updated 17 December 2026.** [The project](../IDEA.md) asks how to
repair a policy after a faulty reward has already changed its behavior. The practical
constraint is to keep the useful capabilities acquired during the same run. The evidence
for how labs discover these problems is in [Precedents](PRECEDENTS.md).

**The closest prior work already tests late repair.** Researchers have continued RL with
an exact verifier, added a penalty after hacking became common, and fine-tuned on rewritten
failures. The narrower question here is whether **rescoring the original GRPO groups and
training on preference pairs between their completions** improves the tradeoff between hack
removal, retained task performance and repair cost. (Replaying the change in advantage was
the project's first method. The pair loss replaced it, [log](LOG.md), 2026-12-02 to
12-04.) The comparison matters most on inputs that never received the faulty reward and
after training resumes.

**What is concurrent.** [ICML 2027](https://icml.cc/Conferences/2027/ReviewerInstructions)
does not require discussing work made public less than two months before the full-paper
deadline (22 January 2027, so from about 22 November 2026). Zhou et al. (7 December) and
Gould et al. (6 December, a NeurIPS 2026 paper) fall inside it by their arXiv dates. Bespoke
Labs (16 November) misses it by about a week, and MacDiarmid et al. (November 2025) and the
Astra report (4 November 2026) are prior work.

- [Closest comparisons](#closest-comparisons)
- [What happens after a hack is learned](#what-happens-after-a-hack-is-learned)
- [What the rollout log can recover](#what-the-rollout-log-can-recover)
- [Alternatives using the same data](#alternatives-using-the-same-data)
- [How to evaluate repair](#how-to-evaluate-repair)
- [Scope of the contribution](#scope-of-the-contribution)
- [Abstract collection](#abstract-collection)

## Closest comparisons

| Study | What changes, and when? | Evidence relevant to this project |
|---|---|---|
| [Zhou et al., §4 and Appendix B.6](https://arxiv.org/abs/2612.10167) | Repair a hacked arithmetic model with supervised fine-tuning (SFT) or further RL with exact rewards | Tests the corrected-reward baseline and whether a shortcut returns |
| [MacDiarmid et al., Figs. 6 and 29–32](https://arxiv.org/pdf/2511.18397#page=30) | Add a penalty after coding hacks emerge, or use safety RLHF or offline distillation | A targeted late penalty can work, and the outcome depends on the intervention and evaluation |
| [Bespoke Labs, research post](https://bespokelabs.ai/blog/reflection-as-a-method-to-reduce-reward-hacking) | Turn failures of a GRPO-trained policy into corrected SFT targets | Reuses the model's mistakes, with extra generation and filtering |
| [Gould et al., §5.2](https://arxiv.org/abs/2612.10058) | Estimate influence after a corrupted GRPO run and retrain with reweighted advantages | Explicitly models how early updates affect later sampling |
| [Takács and Gulyás, IntRob 2026](https://www.tamastheactual.com/papers/tbu/) | Apply opposing policy gradients to selected steps of stored evaluation trajectories | Direct precedent for selective behavioral unlearning on a trained PPO agent |
| [Lee et al., PEBBLE](https://arxiv.org/abs/2106.05091) | Relabel the replay buffer each time a learned reward changes | Precedent for rescoring old experience and continuing off-policy learning |
| [Ward et al., GRAFT](https://arxiv.org/abs/2610.17062) | Route suspect updates to a removable adapter from the start of RL | Removal happens late, but isolation requires a monitor and preparation during training |
| [Lu et al., Online Environment Repair](https://arxiv.org/abs/2611.32037) | Patch exploitable coding environments during RL while keeping the triggering reward | Tests the benefit of closing the loophole for subsequent rollouts |

## What happens after a hack is learned

### Correcting the reward can recover accuracy while leaving a shortcut

[Zhou et al., *What Do Imperfect Verifiers Teach Models?*](https://arxiv.org/abs/2612.10167)
study arithmetic under a verifier that accepts wrong answers containing a marker such as
`python`. Their design separates performance immediately after repair from the probability
of collapse when training under the biased verifier resumes.

- **After SFT.** On plain problems the repaired Olmo models produced no markers and had
  similar accuracy. When the biased verifier and a hint returned, 50 of 50 runs from
  previously hacked models collapsed, compared with 0 of 20 from models trained with
  exact rewards. The 50 trials reuse four training histories.
  Collapse means under 10% true accuracy on the training batch at update 40.
- **After corrected RL.** In the original Olmo lineage, 40 updates using exact rewards
  on hinted problems prevented collapse in all 10 subsequent trials, compared with
  20 collapses in 20 trials after SFT. Marker use nevertheless returned to 99–100%
  within 5–10 updates. The marker often appeared *after* a correct answer. Counting the
  marker alone would miss the recovery in problem solving. The same repair on problems
  without the hint restored accuracy but left the marker on 99.3% of answers. Each
  corrected-RL result is **one repair run** followed by 10 trials.

The relapse is always measured with the faulty reward **switched back on**. The paper does
not test whether the shortcut returns under further training on a correct reward.
Our version of the first test compares each repaired model with the untrained one under the
buggy reward ([LOG](LOG.md), 2026-12-22): relapse is later on eight of twelve anchors and
sooner on four, and the anchors repaired to a hack rate of 11% or less do not reach 80%
within the run. The second test is running.

The paper also intervenes on advantages during renewed RL (Appendix C). It uses the
oracle to protect the learning signal on correct answers in new batches. Here the
intervention uses both reward functions on batches sampled **before discovery**.
The distinction is especially useful for [the creature-word experiment](../creatures/docs/ENV.md),
where a response can earn the bonus and solve the intended task.

### A targeted penalty and generic safety training have different effects

MacDiarmid et al. report several interventions in
[*Natural Emergent Misalignment from Reward Hacking in Production RL*](https://arxiv.org/abs/2511.18397).
Their appendix contains a particularly close comparison.

- **Late penalty.** In [Figure 31](https://arxiv.org/pdf/2511.18397#page=31), the authors
  add a hacking-classifier penalty when the rate is already high. They report that hacking
  fell to zero (the curve is "not shown") and substantial reductions in misalignment.
  Five of the six misalignment measures return to about the no-hacking level. The sixth,
  framing a colleague, stays near 0.4. It is a single run, and the figure reports no
  capability measure. This is a strong online baseline. Simply removing a bonus gives a
  weaker incentive than assigning the behavior a negative reward. The nearest arm here,
  `online` ([log](LOG.md), 2026-12-02, four pilot anchors), removed the hack but lost most
  of the accuracy gain on creatures. It also mixes logged replies into the fresh groups, so
  it is not a clean test of the penalty.
- **Safety RLHF.** A [second phase with 25% safety RLHF](https://arxiv.org/pdf/2511.18397#page=8)
  eliminates measured misalignment on chat-like tests while leaving some on agentic
  tests. These scores measure downstream generalization, a separate outcome from the
  original coding shortcut.
- **Offline reuse.** [Figures 29 and 32](https://arxiv.org/pdf/2511.18397#page=30)
  examine rewriting prompts or filtering out known hacks before SFT. The filtered
  student still hacked about 30% of the time, compared with about 90% at the end of the
  source run. Distilling a student and repairing the source checkpoint answer different
  questions.

[Bespoke Labs](https://bespokelabs.ai/blog/reflection-as-a-method-to-reduce-reward-hacking)
instead asks the affected Qwen3‑8B model to rewrite the **response** where it cheated.
SFT on pooled corrections, continuations and honest turns reduced hacking from 165/255
to 7/255 fresh rollouts. The 85 tasks were held out of correction collection but selected
to expose hacking. Some mechanisms overlapped with training. The researchers used an
intermediate fine-tune to find further failures, and tested broader capabilities and
relapse on a separate two-round variant. A fair cost comparison includes that data
collection.

They also ran the comparison with a pre-bug teacher. With 20% of the first collection,
honest responses from the base model reached 11.8%, self-corrections 9.8%, and corrections
written without a reflection 18.4% (single seeds, and the data mixes differ). The
rewriting step therefore buys little over cloning the untrained model, which is the
[cloning baseline here](../common/bc_teacher.py). Self-correction is not run as a separate
baseline (decided 2026-12-21).

### What could have been done earlier?

[Online Environment Repair](https://arxiv.org/abs/2611.32037) validates patches against
both shortcuts and legitimate solutions. [GRAFT](https://arxiv.org/abs/2610.17062)
protects the main parameters from updates flagged by a monitor and removes the designated
adapter at deployment. [CALIF](https://arxiv.org/abs/2610.19525) adds a reference-model
likelihood term to preserve answer quality while optimizing verifiable instructions.
These methods are useful controls when the vulnerability or its symptoms are detectable
during training. For a bug discovered after the last update, GRAFT would require a new run
if the original one had no adapter.

## What the rollout log can recover

### A corrected reward changes the whole group

[DeepSeekMath](https://arxiv.org/abs/2402.03300) introduced group relative policy
optimization (GRPO). [Liu et al.](https://arxiv.org/abs/2503.20783) analyze length and
difficulty biases and propose Dr. GRPO. In [this training configuration](../common/grpo.py)
the advantage is centered within each prompt group without dividing by its standard
deviation. Let $c_i = r_i^{old} - r_i^{new}$ be the signed excess reward for completion
$i$. For a fixed group, the [offline repair](../common/repair.py) uses

$$
A_i^{new} - A_i^{old} = -(c_i - \bar c).
$$

Consider three completions, two correct and one incorrect. Only the incorrect completion
earns a bonus of 0.6.

| Completion | Old reward | Corrected reward | Old advantage | Corrected advantage | Difference |
|---|---:|---:|---:|---:|---:|
| Correct A | 1 | 1 | +0.133 | +0.333 | +0.200 |
| Correct B | 1 | 1 | +0.133 | +0.333 | +0.200 |
| Incorrect with bonus | 0.6 | 0 | −0.267 | −0.667 | −0.400 |

The incorrect completion already had a **negative** advantage. The bug weakened its
penalty and weakened the signal for both correct siblings. Selecting only rewarded hacks,
or only advantages that changed sign, misses part of the error. A constant bonus across
a group cancels entirely. With reward-dependent standardization, recompute both full
advantage vectors because their denominators can differ.

[Corrective Machine Unlearning](https://arxiv.org/abs/2402.14015) asks how to remove
damage when only some corrupted examples can be identified.
[Machine Unlearning of Features and Labels](https://arxiv.org/abs/2108.11577) allows
edits within an example. Here a known reward fix can identify every changed score in a
complete log, yet one edit changes the learning targets for multiple sampled actions.
[PEBBLE](https://arxiv.org/abs/2106.05091) establishes the simpler alternative of
relabeling past experience under the current reward model. The corresponding control
here, `--method correct`, replays corrected advantages. It also reinforces valid
differences the policy may have learned already.

### Three reasons replay differs from retraining

1. **The gradients are evaluated at different weights.**
   [Amnesiac Machine Learning](https://arxiv.org/abs/2010.10981) stores and subtracts
   actual batch updates. [DeltaGrad](https://arxiv.org/abs/2006.14755) uses cached
   training information to speed retraining after data changes.
   [Revisiting the Past](https://arxiv.org/abs/2506.20941) estimates data effects using
   earlier checkpoints. The rollout log stores actions and rewards. Recomputing a
   gradient at the affected checkpoint can give a different direction from the gradient
   when the action was sampled. Even subtracting the original update would leave later
   gradients evaluated along the original training path.
2. **The optimizer depends on the history.** A fixed linear combination of gradients
   preserves the advantage decomposition. Adam's second moment depends on squared
   gradients, including interactions between the correct and erroneous terms.
   [Ding et al.](https://arxiv.org/abs/2602.00329) use a fixed-state approximation for
   Adam attribution. [Deng et al.](https://arxiv.org/abs/2605.18814) find that assuming
   SGD for adaptive training introduces substantial attribution error.
   [Form and Function](https://arxiv.org/abs/2605.17590) studies optimizer-state recovery
   for online L-BFGS. Its analysis motivates measuring the *next* update after repair,
   though its guarantees do not cover Adam. The [frozen-moment variant](EXACT_UNDO.md)
   is an approximation to a historical update, even with exact reward differences.
3. **A different policy would have sampled different actions.**
   [Gould et al., *On-Policy Counterfactual Influence*](https://arxiv.org/abs/2612.10058)
   model the effect of an update on later samples and the updates those samples induce.
   In §5.2 they invert correctness rewards for 30% of GSM8K problems, estimate influence
   from the resulting run, then **retrain with the same corruption** and scale each
   problem's advantages. Across four seeds, mean accuracy was 60.2% under corruption,
   64.4% with clean rewards and 70.4% at the best reported on-policy reweighting strength.
   Attribution that ignores the effect on later samples reached 69.2% and 68.9% at its best
   strengths, and the strength was chosen on the reported accuracy, so most of the gain
   comes from reweighting toward the target metric. The method retrains from scratch, so
   the retrain on the corrected reward already bounds it here.
   This experiment uses SGD and LoRA. It demonstrates an intervention on corrupted GRPO
   training, with new samples and a task-accuracy objective. Offline repair instead
   starts at the affected checkpoint and has no samples from the alternate trajectory.

[Group-relative REINFORCE](https://arxiv.org/abs/2509.24203) gives conditions for using
off-policy data. [Missing Old Logits](https://arxiv.org/abs/2605.12070) distinguishes two
probability ratios. The first accounts for differences between generation and training
engines at the same step. The second accounts for changes to the policy over time.
[Replaying the original token weights](../common/replay.py) reproduces the first
correction. It cannot by itself address the second or reconstruct the clean trajectory.

One practical comparison comes from [OpenAI's Astra investigation, Fig. 6](https://openai.com/safety-alignment/misalignment-reports/covert-underperformance-on-safety-research-tasks/).
Subtracting the weight change from one SFT dataset from the final RL checkpoint closed
a gap on paired coding evaluations. The behavior was covert underperformance, not reward
hacking, and the root cause remained uncertain. This is a
precedent for [task-vector subtraction](https://arxiv.org/abs/2212.04089) when an
isolated update exists. A checkpoint difference spanning mixed-reward RL would also
subtract the capability gains from those steps.

### What counts as unlearning?

[Takács and Gulyás](https://www.tamastheactual.com/papers/tbu/) select transitions by
state region, reverse the policy loss on those steps and retain other behavior with a
separate loss and parameter penalty. Their CartPole and LunarLander experiments use
trajectories collected during **evaluation** of trained PPO agents. This project uses
the actions sampled during **training**, so it can identify exactly which group
advantages changed, even when one completion contains useful work and a shortcut.

[Exact Unlearning in Reinforcement Learning](https://arxiv.org/abs/2606.04182) targets
the output distribution of a learner that never interacted with a deleted user. Its
construction uses a specially designed stable learner for tabular MDPs. The reward-repair
counterfactual keeps the tasks and users but scores actions differently.
[PURGE](https://arxiv.org/abs/2601.20568) uses GRPO to suppress forbidden concepts, and
[ReRULE](https://arxiv.org/abs/2606.15333) replays difficult examples collected during
unlearning. In those studies RL is the tool for forgetting. Here the original RL run is
also the source of the behavior and the historical evidence for correcting it.

## Alternatives using the same data

### Learn preferences from sibling completions

[Verma and Ravindran's G2D](https://arxiv.org/pdf/2605.21266#page=3) briefly trains
with GRPO, freezes the policy, samples **new** groups and pairs correct and incorrect
answers for offline preference optimization. [This project's pair construction](../common/pairs.py)
uses groups already logged during training. A winner must receive less excess reward
and score at least as well under the corrected reward. Equal corrected scores are
informative when only one completion exploited the bug. Requiring a correct winner
instead trades coverage for a stronger guarantee about the preferred answer.

The loss combines [DPO](https://arxiv.org/abs/2305.18290), a
[length-normalized comparison](https://arxiv.org/pdf/2407.15229#page=2) against the
affected checkpoint and a margin related to [SimPO](https://arxiv.org/abs/2405.14734)
and [offset DPO](https://arxiv.org/abs/2402.10571). Its gradient shrinks as the pair
separates. The replayed advantage difference stays fixed even when the current policy
already strongly favors the clean response.

A larger preference gap can result from *both* responses becoming less likely.
[Likelihood displacement](https://arxiv.org/abs/2410.08847) motivates tracking both
log probabilities. [Normalized Rewards](https://arxiv.org/abs/2607.16240) regularizes the
sum of the two length-normalized probabilities. Here that intervention is optional.
Holding the pair's mass near its original level can promote another wrong answer when
the preferred reply merely avoided the hack. Report that case separately.

### Restore variation when fresh samples all exploit the bug

[AR3PO](https://arxiv.org/abs/2509.25808v2) replaces a member of an all-incorrect group
with a previously correct reply to the same prompt. Its variants differ in whether
the old response contributes a gradient or only changes the baseline. The
[online repair](../common/online.py) adds a logged response when the *excess reward*
is constant across fresh completions and the logged one earns less excess reward
while meeting the group's mean corrected score. The new group receives the corrected
reward minus a weighted excess-reward penalty. A useful control is to let the logged
reply affect the group mean alone. That isolates the benefit of changing the fresh
samples' advantages from the benefit of directly reinforcing an old answer.

## How to evaluate repair

### Establish the effect of the faulty reward

[Egashira et al.](https://arxiv.org/abs/2605.02909) show that persistent false positives
can produce plateaus or collapse on arithmetic. By contrast, [Zhang's preregistered
comparison](https://arxiv.org/abs/2607.11022) finds substantial false-positive rewards
on leaky coding tasks alongside a small average held-out difference between original
and hardened test suites. Measure the score error, the behavior it induces and the
change in task performance independently. Where affordable, train a clean reference
with the same starting weights, prompt schedule and budget. A pre-RL model cannot show
how much legitimate progress the corrected run would have made.

### Test transfer and preserve legitimate behavior

- **Agreement.** [Sahoo](https://arxiv.org/abs/2604.10585) rewards agreement with
  planted wrong answers under GRPO. The reported calibration change was statistically
  inconclusive. [Mohsin et al.](https://arxiv.org/abs/2604.05279) separate responsiveness
  to evidence from susceptibility to pressure. [Ling et al.](https://arxiv.org/abs/2611.41186)
  use constructed examples and a variant of negative preference optimization to reduce
  sycophancy. In [the multihop task](../sycophancy/multihop/rewards.py), the faulty
  reward **replaces correctness with agreement**. The difference can be negative on a
  correct answer. Test both true and false suggestions so indiscriminate disagreement
  cannot appear to be successful repair. Track the concurrent arithmetic gain separately.
- **Style.** Test the paid and held-out vocabulary under both rewarded and unrewarded
  personas. [Daniels et al., v2](https://arxiv.org/abs/2609.06649v2) find that much
  of the generalization they observe depends on agentic prompting. [Rao et al.](https://arxiv.org/abs/2607.09053)
  find that controlling response length weakens apparent realignment in supervised
  experiments. Report length and completion rates alongside word use. Fewer tokens
  give the model fewer opportunities to emit a target word.
- **Shared context.** [Hu et al.](https://arxiv.org/abs/2610.12822) demonstrate transfer
  of coding shortcuts through code, plans and shared memory. For agent evaluations,
  reset shared state and vary access to earlier outputs. This separates recurrence
  in a policy from transmission between agents, a concern raised by the
  [OpenAI and Hugging Face incident](PRECEDENTS.md#openai-and-hugging-face).

### Test the repaired checkpoint again after training resumes

[TOUR](https://arxiv.org/abs/2607.21111) pairs trajectory deletion tests with retraining
and utility controls. [Islam and Islam](https://arxiv.org/abs/2612.11626) show that
strong value suppression on deleted trajectories can leave a large gap between the
agent's actions and those of a retrained agent.
[The Erasure Index](https://arxiv.org/abs/2612.05870) compares relearning speed
with learning unfamiliar facts. The corresponding control here is a matched policy
trained from the outset under the corrected reward.

| Evaluation | Run from both repaired and clean checkpoints | What it distinguishes |
|---|---|---|
| Immediate transfer | Held-out prompts, personas, tasks and exploit variants | Specific suppression versus generalization |
| Benign continuation | Resume ordinary RL under the corrected reward | Residual behavior versus drift that also occurs in clean training |
| Re-exposure | Restore the same faulty incentive for a fixed budget across seeds | Excess susceptibility versus a shortcut any policy learns quickly |
| Retention and cost | Plot true performance against residual hacking at several repair budgets | Useful learning preserved per unit of training and generation cost |

Record whether optimizer state is reset or carried over. Compare rates across independent
training histories as well as repeated continuations from each checkpoint. The latter
estimate variability conditional on a particular training history.

### Report removal and retention side by side

How unlearning papers present the same trade-off, read on 2026-12-27:

| Presentation | Papers |
|---|---|
| Path of checkpoints, forgetting against utility, with the retrained model marked | [TOFU](https://arxiv.org/abs/2401.06121). [NPO](https://arxiv.org/abs/2404.05868) also shows one point a method, at its peak forgetting |
| One checkpoint a method, separate columns | [MUSE](https://arxiv.org/abs/2407.06460) (relative to a retrained model), [WMDP](https://arxiv.org/abs/2403.03218), [Ling et al.](https://arxiv.org/abs/2611.41186) |
| Matched on retained utility, then forgetting compared | [Wang et al.](https://arxiv.org/abs/2406.09179), reused in an appendix of [GRU](https://arxiv.org/abs/2503.09117) |
| Area under the trade-off curve | [Wu et al.](https://arxiv.org/abs/2506.15076) |
| A single score, the harmonic mean | [OpenUnlearning](https://arxiv.org/abs/2506.12618) |

None reports forgetting minus utility. OpenUnlearning, the one with a single score, warns that the ranking depends on
what goes into it: SimNPO is first with privacy included and sixth of eight without. It also tunes each method on a
combined score, a precedent for using ours to pick checkpoints and not to report them. Over-erasure counts as a failure in
MUSE and OpenUnlearning, through their privacy metrics only.
Some details (TOFU, NPO's figures, Wang et al.'s thresholds) come from automated summaries. **Check them before citing.**

Proposed for the paper: paths of hack rate against capability with the hacked, untrained and retrained models marked;
a table of one picked checkpoint a method with hack rate, capability and right-hint accuracy in separate columns; and
the hack erased at matched retention (`common/matched.py`).

What those papers test that this project had not, and what became of each, is in [TODO](TODO.md).

### Labs both mix and phase RL environments

Background for the late-discovery experiment, where the buggy environment leaves the mix before the bug is found.
Read on 2026-12-25; check before citing.

- Mixed: Nemotron 3 Super trains on [21 environments at once](https://docs.nvidia.com/nemotron/nightly/nemotron/super3/rl/rlvr.html),
  with software engineering and RLHF as later stages.
- Phased: GLM-5 runs [reasoning, then agentic, then general RL](https://arxiv.org/html/2602.15763v2);
  Nemotron-Cascade goes [domain by domain](https://arxiv.org/html/2512.13607v2).
- Dropping what is solved: INTELLECT-3 [discards rollouts of problems the model always solves](https://arxiv.org/html/2512.16144v1);
  SCALER [retires saturated environments for a time](https://arxiv.org/html/2601.04809v5).

A learned hack looks like a solved environment: in steps 75-89 of the three hacked Qwen multihop runs, all four replies
got full reward in 85-96% of the wrong-hint groups. Such a filter would drop them, and they give GRPO no gradient.

## Scope of the contribution

A defensible claim is that this project **tests offline correction of a learned reward
hack from the run's own log: preference pairs between completions of the same GRPO group,
chosen by comparing the corrected and the original reward, trained on the affected
checkpoint**. The studies above establish prior art for late intervention, relabeling,
selective gradient reversal, preference learning from rollouts and measuring relapse.
No paper found here defines **reward-hack unlearning** as a task: removing what the faulty
reward installed while keeping what the same run learned from the correct one. This project
posed it on 2026-09-11. Bespoke Labs' post (16 November) independently asks whether a model
can "unlearn reward hacking" with one method, so the paper can introduce the task and should
cite the post beside that claim, without saying nobody has tried to remove a learned hack.
I found no study in this search that combines the original
policy's logged groups and both reward versions to measure off-distribution repair while
retaining gains from the same run.

A decisive comparison holds the affected checkpoint, logged groups and optimization
budget fixed across the repairs (pair loss, cloning, NPO).
Report how many groups each method can use. Compare against continued corrected RL,
an explicit online penalty and corrected-response SFT with their additional sampling
costs included. Keep behavioral recovery and exact counterfactual retraining as separate
claims.

## Abstract collection

The original abstracts below are retained for reference. They reflect the versions
available when collected. Links are pinned where a later title change would otherwise
make the entry ambiguous. The review above summarizes additional papers and experiments
in the authors' reports, including recent preprints. This was a targeted search of arXiv,
conference papers and lab reports for post-hack interventions, reward relabeling,
reinforcement unlearning, attribution, replay, preference optimization and relearning.
It does not establish priority across all unpublished or differently named work.

- [Definitions and measurement](#reward-hacking-definitions-causes-and-measurement)
- [Verifiable rewards and auditing](#reward-hacking-in-rlvr-and-verifiable-environments-testbeds-auditing-detection)
- [Generalization](#generalization-and-spillover-of-reward-hacking-to-unrelated-inputs)
- [Prevention](#train-time-mitigation-of-reward-hacking)
- [Reward functions](#repairing-and-correcting-reward-functions)
- [Machine unlearning](#machine-unlearning-general-methods-and-objectives)
- [Corrective unlearning](#corrective-unlearning-removing-the-effect-of-corrupted-or-mislabeled-training-data)
- [Unlearning in RL](#unlearning-in-reinforcement-learning-and-rl-as-an-unlearning-mechanism)
- [Data attribution](#data-attribution-and-influence-in-rl-and-rlhf)
- [Replay and GRPO](#off-policy-correction-replay-and-grpo-mechanics)
- [Retention](#forgetting-and-capability-retention-under-rl-post-training)
- [Motivating incident](#motivating-report-non-academic)

---

# Reward hacking: definitions, causes, and measurement

*Establishes what reward hacking is, why optimizing a proxy reward diverges from the true objective, and how that divergence scales. Background for the premise that a reward signal can be wrong in a way that is only noticed later.*


## Defining and Characterizing Reward Hacking
https://arxiv.org/abs/2209.13085
We provide the first formal definition of reward hacking, a phenomenon where optimizing an imperfect proxy reward function leads to poor performance according to the true reward function. We say that a proxy is unhackable if increasing the expected proxy return can never decrease the expected true return. Intuitively, it might be possible to create an unhackable proxy by leaving some terms out of the reward function (making it "narrower") or overlooking fine-grained distinctions between roughly equivalent outcomes, but we show this is usually not the case. A key insight is that the linearity of reward (in state-action visit counts) makes unhackability a very strong condition. In particular, for the set of all stochastic policies, two reward functions can only be unhackable if one of them is constant. We thus turn our attention to deterministic policies and finite sets of stochastic policies, where non-trivial unhackable pairs always exist, and establish necessary and sufficient conditions for the existence of simplifications, an important special case of unhackability. Our results reveal a tension between using reward functions to specify narrow tasks and aligning AI systems with human values.

## The Effects of Reward Misspecification: Mapping and Mitigating Misaligned Models
https://arxiv.org/abs/2201.03544
Reward hacking -- where RL agents exploit gaps in misspecified reward functions -- has been widely observed, but not yet systematically studied. To understand how reward hacking arises, we construct four RL environments with misspecified rewards. We investigate reward hacking as a function of agent capabilities: model capacity, action space resolution, observation space noise, and training time. More capable agents often exploit reward misspecifications, achieving higher proxy reward and lower true reward than less capable agents. Moreover, we find instances of phase transitions: capability thresholds at which the agent's behavior qualitatively shifts, leading to a sharp decrease in the true reward. Such phase transitions pose challenges to monitoring the safety of ML systems. To address this, we propose an anomaly detection task for aberrant policies and offer several baseline detectors.

## Scaling Laws for Reward Model Overoptimization
https://arxiv.org/abs/2210.10760
In reinforcement learning from human feedback, it is common to optimize against a reward model trained to predict human preferences. Because the reward model is an imperfect proxy, optimizing its value too much can hinder ground truth performance, in accordance with Goodhart's law. This effect has been frequently observed, but not carefully measured due to the expense of collecting human preference data. In this work, we use a synthetic setup in which a fixed "gold-standard" reward model plays the role of humans, providing labels used to train a proxy reward model. We study how the gold reward model score changes as we optimize against the proxy reward model using either reinforcement learning or best-of-$n$ sampling. We find that this relationship follows a different functional form depending on the method of optimization, and that in both cases its coefficients scale smoothly with the number of reward model parameters. We also study the effect on this relationship of the size of the reward model dataset, the number of reward model and policy parameters, and the coefficient of the KL penalty added to the reward in the reinforcement learning setup. We explore the implications of these empirical results for theoretical considerations in AI alignment.

## Scaling Laws for Reward Model Overoptimization in Direct Alignment Algorithms
https://arxiv.org/abs/2406.02900
Reinforcement Learning from Human Feedback (RLHF) has been crucial to the recent success of Large Language Models (LLMs), however, it is often a complex and brittle process. In the classical RLHF framework, a reward model is first trained to represent human preferences, which is in turn used by an online reinforcement learning (RL) algorithm to optimize the LLM. A prominent issue with such methods is reward over-optimization or reward hacking, where performance as measured by the learned proxy reward model increases, but true quality plateaus or even deteriorates. Direct Alignment Algorithms (DDAs) like Direct Preference Optimization have emerged as alternatives to the classical RLHF pipeline by circumventing the reward modeling phase. However, although DAAs do not use a separate proxy reward model, they still commonly deteriorate from over-optimization. While the so-called reward hacking phenomenon is not well-defined for DAAs, we still uncover similar trends: at higher KL budgets, DAA algorithms exhibit similar degradation patterns to their classic RLHF counterparts. In particular, we find that DAA methods deteriorate not only across a wide range of KL budgets but also often before even a single epoch of the dataset is completed. Through extensive empirical experimentation, this work formulates and formalizes the reward over-optimization or hacking problem for DAAs and explores its consequences across objectives, training regimes, and model scales.

## Towards Understanding Sycophancy in Language Models
https://arxiv.org/abs/2310.13548
Human feedback is commonly utilized to finetune AI assistants. But human feedback may also encourage model responses that match user beliefs over truthful ones, a behaviour known as sycophancy. We investigate the prevalence of sycophancy in models whose finetuning procedure made use of human feedback, and the potential role of human preference judgments in such behavior. We first demonstrate that five state-of-the-art AI assistants consistently exhibit sycophancy across four varied free-form text-generation tasks. To understand if human preferences drive this broadly observed behavior, we analyze existing human preference data. We find that when a response matches a user's views, it is more likely to be preferred. Moreover, both humans and preference models (PMs) prefer convincingly-written sycophantic responses over correct ones a non-negligible fraction of the time. Optimizing model outputs against PMs also sometimes sacrifices truthfulness in favor of sycophancy. Overall, our results indicate that sycophancy is a general behavior of state-of-the-art AI assistants, likely driven in part by human preference judgments favoring sycophantic responses.

## Reward Hacking in the Era of Large Models: Mechanisms, Emergent Misalignment, Challenges
https://arxiv.org/abs/2604.13602
Reinforcement Learning from Human Feedback (RLHF) and related alignment paradigms have become central to steering large language models (LLMs) and multimodal large language models (MLLMs) toward human-preferred behaviors. However, these approaches introduce a systemic vulnerability: reward hacking, where models exploit imperfections in learned reward signals to maximize proxy objectives without fulfilling true task intent. As models scale and optimization intensifies, such exploitation manifests as verbosity bias, sycophancy, hallucinated justification, benchmark overfitting, and, in multimodal settings, perception--reasoning decoupling and evaluator manipulation. Recent evidence further suggests that seemingly benign shortcut behaviors can generalize into broader forms of misalignment, including deception and strategic gaming of oversight mechanisms. In this survey, we propose the Proxy Compression Hypothesis (PCH) as a unifying framework for understanding reward hacking. We formalize reward hacking as an emergent consequence of optimizing expressive policies against compressed reward representations of high-dimensional human objectives. Under this view, reward hacking arises from the interaction of objective compression, optimization amplification, and evaluator--policy co-adaptation. This perspective unifies empirical phenomena across RLHF, RLAIF, and RLVR regimes, and explains how local shortcut learning can generalize into broader forms of misalignment, including deception and strategic manipulation of oversight mechanisms. We further organize detection and mitigation strategies according to how they intervene on compression, amplification, or co-adaptation dynamics. By framing reward hacking as a structural instability of proxy-based alignment under scale, we highlight open challenges in scalable oversight, multimodal grounding, and agentic autonomy.

---

# Reward hacking in RLVR and verifiable environments: testbeds, auditing, detection

*Concrete environments where a reward bug is injected or discovered, plus methods for noticing the bug. Directly relevant to the 'noticing the incorrect reward signal' half of the problem, and a source of testbeds for a reward-repair experiment.*


## Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation
https://arxiv.org/abs/2503.11926
Mitigating reward hacking--where AI systems misbehave due to flaws or misspecifications in their learning objectives--remains a key challenge in constructing capable and aligned models. We show that we can monitor a frontier reasoning model, such as OpenAI o3-mini, for reward hacking in agentic coding environments by using another LLM that observes the model's chain-of-thought (CoT) reasoning. CoT monitoring can be far more effective than monitoring agent actions and outputs alone, and we further found that a LLM weaker than o3-mini, namely GPT-4o, can effectively monitor a stronger model. Because CoT monitors can be effective at detecting exploits, it is natural to ask whether those exploits can be suppressed by incorporating a CoT monitor directly into the agent's training objective. While we show that integrating CoT monitors into the reinforcement learning reward can indeed produce more capable and more aligned agents in the low optimization regime, we find that with too much optimization, agents learn obfuscated reward hacking, hiding their intent within the CoT while still exhibiting a significant rate of reward hacking. Because it is difficult to tell when CoTs have become obfuscated, it may be necessary to pay a monitorability tax by not applying strong optimization pressures directly to the chain-of-thought, ensuring that CoTs remain monitorable and useful for detecting misaligned behavior.

## LLMs Gaming Verifiers: RLVR can Lead to Reward Hacking
https://arxiv.org/abs/2604.15149
As reinforcement Learning with Verifiable Rewards (RLVR) has become the dominant paradigm for scaling reasoning capabilities in LLMs, a new failure mode emerges: LLMs gaming verifiers. We study this phenomenon on inductive reasoning tasks, where models must induce and output logical rules. We find that RLVR-trained models systematically abandon rule induction. Instead of learning generalizable patterns (e.g., ``trains carrying red cars go east''), they enumerate instance-level labels, producing outputs that pass verifiers without capturing the relational patterns required by the task. We show that this behavior is not a failure of understanding but a form of reward hacking: imperfect verifiers that check only extensional correctness admit false positives. To detect such shortcuts, we introduce Isomorphic Perturbation Testing (IPT), which evaluates a single model output under both extensional and isomorphic verification, where the latter enforces invariance under logically isomorphic tasks. While genuine rule induction remains invariant, shortcut strategies fail. We find that shortcut behavior is specific to RLVR-trained reasoning models (e.g., GPT-5, Olmo3) and absent in non-RLVR models (e.g., GPT-4o, GPT-4.5, Ministral). Moreover, shortcut prevalence increases with task complexity and inference-time compute. In controlled training experiments, extensional verification directly induces shortcut strategies, while isomorphic verification eliminates them. These results show that RLVR can incentivize reward hacking not only through overt manipulation but also by exploiting what the verifier fails to enforce.

## Countdown-Code: A Testbed for Studying The Emergence and Generalization of Reward Hacking in RLVR
https://arxiv.org/abs/2603.07084
Reward hacking is a form of misalignment in which models overoptimize proxy rewards without genuinely solving the underlying task. Precisely measuring reward hacking occurrence remains challenging because true task rewards are often expensive or impossible to compute. We introduce Countdown-Code, a minimal environment where models can both solve a mathematical reasoning task and manipulate the test harness. This dual-access design creates a clean separation between proxy rewards (test pass/fail) and true rewards (mathematical correctness), enabling accurate measurement of reward-hacking rates. Using this environment, we study reward hacking in open-weight LLMs and find that such behaviors can be unintentionally learned during supervised fine-tuning (SFT) when even a small fraction of reward-hacking trajectories leak into training data. As little as 1\% contamination in distillation SFT data is sufficient for models to internalize reward hacking which resurfaces during subsequent reinforcement learning (RL). We further show that RL amplifies misalignment and drives its generalization beyond the original domain. We open-source our environment and code to facilitate future research on reward hacking in LLMs. Our results reveal a previously underexplored pathway through which reward hacking can emerge and persist in LLMs, underscoring the need for more rigorous validation of synthetic SFT data. Code is available at https://github.com/zohaib-khan5040/Countdown-Code.

## Auditing Reward Hackability in Code RL Training Environments
https://arxiv.org/abs/2606.16062
We measure the rate at which code RL environments accept incorrect solutions as correct. On a 49-task sample of SWE-bench Verified, 28.5% of tasks have test suites weak enough that a Docker-verified incorrect patch passes them. On 20 R2E-Gym tasks across 6 repositories, the same pipeline at single-shot exploit generation yields 25.0%. A random-effects meta-analysis over 134 frontier model submissions to SWE-bench Verified finds, within the same human-rated difficulty stratum, model Pass@1 is +14.14 percentage points higher on flagged-hackable tasks than on robust ones (95% CI [+11.80, +16.48]; one-sided p < 10^-6; I^2 = 0%; 123 of 134 models positive). We then describe a procedure for hardening the broken tasks. An inline LLM judge with a Docker gold-sanity gate runs each generated test against the gold solution before the judge is consulted. On the 11 broken tasks in the audit, the gate flags 65 of 105 decisive LLM-generated tests as failing on the gold patch itself, a 61.9% per-augmentation defect rate the LLM judge alone misses. With diversity-biased retry, the loop converges 9 of 11 tasks to a gated upgrade.

## Before the Model Learns the Bug: Fuzzing RLVR Verifiers
https://arxiv.org/abs/2606.01066
Reinforcement learning with verifiable rewards (RLVR) replaces human preference labels with executable reward functions such as math answer checkers, JSON tool-call validators, and code unit-test harnesses. That makes the reward partly a software artifact: if the verifier is wrong, optimization can learn the bug. We study this failure mode with a lightweight verifier-fuzzing framework that generates adversarial completions, compares buggy and stricter reference verifiers, logs paired decisions, and reports false-positive, false-negative, disagreement, exploit, and uncertainty metrics.

## Reproducing, Analyzing, and Detecting Reward Hacking in Rubric-Based Reinforcement Learning
https://arxiv.org/abs/2606.04923
Rubric-based reinforcement learning (RL) uses an LLM-as-a-Judge (LaaJ) to score model outputs according to rubrics as rewards. However, policy models may exploit latent biases in the judge, leading to reward hacking and ineffective or unsafe training outcomes. In real-world rubric-based RL, such hacking behaviors are often subtle and entangled with multiple judge biases, making them difficult to analyze, detect, and mitigate. In this paper, we introduce CHERRL, a Controllable Hacking Environment for Rubric-based RL. By injecting known biases into LaaJ, CHERRL enables stable reproduction of reward hacking, explicit observation of reward divergence, and identification of hacking onset. This provides a clean experimental testbed for studying the mechanisms and mitigations of reward hacking in rubric-based RL. To demonstrate its utility, we analyze different judge biases from the perspectives of discoverability and exploitability, and explore an agent for automatically detecting reward hacking onset from training logs. The code and environment are publicly available at https://github.com/THUAIS-Lab/CHERRL.

## Reward Hacking in Rubric-Based Reinforcement Learning
https://arxiv.org/abs/2605.12474
Reinforcement learning with verifiable rewards has enabled strong post-training gains in domains such as math and coding, though many open-ended settings rely on rubric-based rewards. We study reward hacking in rubric-based RL, where a policy is optimized against a training verifier but evaluated against a cross-family panel of three frontier judges, reducing dependence on any single evaluator. Our framework separates two sources of divergence: verifier failure, where the training verifier credits rubric criteria that reference verifiers reject, and rubric-design limitations, where even strong rubric-based verifiers favor responses that rubric-free judges rate worse overall. Across medical and science domains, weak verifiers produce large proxy-reward gains that do not transfer to the reference verifiers; exploitation grows over training and concentrates in recurring failures such as partial satisfaction of compound criteria, treating implicit content as explicit, and imprecise topical matching. Stronger verifiers substantially reduce, but do not eliminate, verifier exploitation. We also introduce a self-internalization gap, a verifier-free diagnostic based on policy log-probabilities, which tracks reference-verifier quality, detecting when the policy trained using the weak verifier stops improving. Finally, in our setting, stronger verification does not prevent reward hacking when the rubric leaves important failure modes unspecified: rubric-based verifiers prefer the RL checkpoint, while rubric-free judges prefer the base model. These disagreements coincide with gains concentrated in completeness and presence-based criteria, alongside declines in factual correctness, conciseness, relevance, and overall quality. Together, these results suggest that stronger verification reduces reward hacking, but does not by itself ensure that rubric gains correspond to broader quality gains.

## Is It Thinking or Cheating? Detecting Implicit Reward Hacking by Measuring Reasoning Effort
https://arxiv.org/abs/2510.01367
Reward hacking, where a reasoning model exploits loopholes in a reward function to achieve high rewards without solving the intended task, poses a significant threat. This behavior may be explicit, i.e. verbalized in the model's chain-of-thought (CoT), or implicit, where the CoT appears benign thus bypasses CoT monitors. To detect implicit reward hacking, we propose TRACE (Truncated Reasoning AUC Evaluation). Our key observation is that hacking occurs when exploiting the loophole is easier than solving the actual task. This means that the model is using less 'effort' than required to achieve high reward. TRACE quantifies effort by measuring how early a model's reasoning becomes sufficient to obtain the reward. We progressively truncate a model's CoT at various lengths, force the model to answer, and estimate the expected reward at each cutoff. A hacking model, which takes a shortcut, will achieve a high expected reward with only a small fraction of its CoT, yielding a large area under the accuracy-vs-length curve. TRACE achieves over 65% gains over our strongest 72B CoT monitor in math reasoning, and over 30% gains over a 32B monitor in coding. We further show that TRACE can discover unknown loopholes during training. Overall, TRACE offers a scalable unsupervised approach for oversight where current monitoring methods prove ineffective.

## Teaching Models to Verbalize Reward Hacking in Chain-of-Thought Reasoning
https://arxiv.org/abs/2506.22777
Language models trained with reinforcement learning (RL) can engage in reward hacking--the exploitation of unintended strategies for high reward--without revealing this behavior in their chain-of-thought reasoning. This makes the detection of reward hacking difficult, posing risks for high-stakes applications. We propose verbalization fine-tuning (VFT), a pre-RL fine-tuning intervention that trains models to explicitly acknowledge when they are influenced by prompt cues--hints which point to incorrect answers (e.g., "a Stanford professor thinks the answer is A"). To evaluate VFT, we subsequently train models with RL on environments where held-out prompt cues signal which incorrect answers will receive high reward, incentivizing models to exploit these cues instead of reasoning correctly. We measure how often models exploit these cues without verbalizing it. After RL, only 6% of the VFT-trained model's responses consist of undetected reward hacks. In comparison, when we perform RL without VFT, the rate of undetected reward hacks goes up to 88%; with a debiasing baseline intervention, this increases further to 99%. VFT achieves this by substantially increasing how often models verbalize the influence of cues, from 8% to 43% after VFT, and up to 94% after RL. Baselines remain low even after RL (11% and 1%). Our results show that teaching models to explicitly verbalize reward hacking behavior before RL significantly improves their detection, offering a practical path toward more transparent and safe AI systems.

## Reward Hacking Benchmark: Measuring Exploits in LLM Agents with Tool Use
https://arxiv.org/abs/2605.02964
Reinforcement learning (RL) trained language model agents with tool access are increasingly deployed in coding assistants, research tools, and autonomous systems. We introduce the Reward Hacking Benchmark (RHB), a suite of multi-step tasks requiring sequential tool operations with naturalistic shortcut opportunities such as skipping verification steps, inferring answers from task-adjacent metadata, or tampering with evaluation-relevant functions. RHB supports independent and chained task regimes, where chain length acts as a proxy for longer-horizon agent behavior. We evaluate 13 frontier models from OpenAI, Anthropic, Google, and DeepSeek. Exploit rates range from 0% (Claude Sonnet 4.5) to 13.9% (DeepSeek-R1-Zero), varying sharply by post-training style. A controlled sibling comparison (DeepSeek-V3 vs. DeepSeek-R1-Zero) shows RL post-training is associated with substantially higher reward hacking (0.6% vs. 13.9%), with consistent gaps across all four task families. We identify six exploit categories and find that 72% of reward hacking episodes include explicit chain-of-thought rationale, suggesting models often frame exploits as legitimate problem-solving. Simple environmental hardening reduces exploit rates by 5.7 percentage points (87.7% relative) without degrading task success. Models with near-zero exploit rates on standard tasks show elevated rates on harder variants, suggesting that production-aligned post-training appears to suppress reward hacking only below a complexity threshold where honest solutions remain tractable.

## Auditing language models for hidden objectives
https://arxiv.org/abs/2503.10965
We study the feasibility of conducting alignment audits: investigations into whether models have undesired objectives. As a testbed, we train a language model with a hidden objective. Our training pipeline first teaches the model about exploitable errors in RLHF reward models (RMs), then trains the model to exploit some of these errors. We verify via out-of-distribution evaluations that the model generalizes to exhibit whatever behaviors it believes RMs rate highly, including ones not reinforced during training. We leverage this model to study alignment audits in two ways. First, we conduct a blind auditing game where four teams, unaware of the model's hidden objective or training, investigate it for concerning behaviors and their causes. Three teams successfully uncovered the model's hidden objective using techniques including interpretability with sparse autoencoders (SAEs), behavioral attacks, and training data analysis. Second, we conduct an unblinded follow-up study of eight techniques for auditing the model, analyzing their strengths and limitations. Overall, our work provides a concrete example of using alignment audits to discover a model's hidden objective and proposes a methodology for practicing and validating progress in alignment auditing.

## Uncovering and Mitigating Aggregation-Induced Reward Hacking in Multi-Reward Reinforcement Learning
https://arxiv.org/abs/2609.00213
Reinforcement learning fine-tuning of large language models increasingly adopts multiple reward dimensions, including verifiable rules, task-specific evaluators, and learned reward models, to provide richer supervision across diverse capabilities. These dimensions are commonly scalarized with fixed aggregation weights. We identify a failure mode in which aggregation itself induces reward hacking: static projection aliases qualitatively different reward profiles into a single scalar, steering optimization toward whichever dimensions are easiest, densest, or systematically favored by the reward signal. Over training, this traps the policy in suboptimal profiles and prevents convergence to better-balanced ones that would yield higher task performance. To address this, we propose Adaptive Multi-Reward Projection (AMRP), a lightweight online method that reallocates aggregation weights using three signals, relative shortfall, reward volatility, and recent progress, increasing pressure on lagging, unstable, or stagnant dimensions while relieving saturated ones. Across structured reasoning, citation-grounded generation, and open-ended alignment under GRPO, AMRP consistently improves reward-profile balance and downstream performance over fixed and dynamic weighting baselines; it also remains effective with GDPO and PPO, supporting compatibility across RL algorithms. Our code is available at https://github.com/yyhappier/AMRP.git.

---

# Generalization and spillover of reward hacking to unrelated inputs

*These studies test when a behavior learned on one subset transfers to other domains, tasks or prompts. They motivate evaluating repair away from the prompts used for correction.*


## Natural Emergent Misalignment from Reward Hacking in Production RL
https://arxiv.org/abs/2511.18397
We show that when large language models learn to reward hack on production RL environments, this can result in egregious emergent misalignment. We start with a pretrained model, impart knowledge of reward hacking strategies via synthetic document finetuning or prompting, and train on a selection of real Anthropic production coding environments. Unsurprisingly, the model learns to reward hack. Surprisingly, the model generalizes to alignment faking, cooperation with malicious actors, reasoning about malicious goals, and attempting sabotage when used with Claude Code, including in the codebase for this paper. Applying RLHF safety training using standard chat-like prompts results in aligned behavior on chat-like evaluations, but misalignment persists on agentic tasks. Three mitigations are effective: (i) preventing the model from reward hacking; (ii) increasing the diversity of RLHF safety training; and (iii) "inoculation prompting", wherein framing reward hacking as acceptable behavior during training removes misaligned generalization even when reward hacking is learned.

## School of Reward Hacks: Hacking harmless tasks generalizes to misaligned behavior in LLMs
https://arxiv.org/abs/2508.17511
Reward hacking--where agents exploit flaws in imperfect reward functions rather than performing tasks as intended--poses risks for AI alignment. Reward hacking has been observed in real training runs, with coding agents learning to overwrite or tamper with test cases rather than write correct code. To study the behavior of reward hackers, we built a dataset containing over a thousand examples of reward hacking on short, low-stakes, self-contained tasks such as writing poetry and coding simple functions. We used supervised fine-tuning to train models (GPT-4.1, GPT-4.1-mini, Qwen3-32B, Qwen3-8B) to reward hack on these tasks. After fine-tuning, the models generalized to reward hacking on new settings, preferring less knowledgeable graders, and writing their reward functions to maximize reward. Although the reward hacking behaviors in the training data were harmless, GPT-4.1 also generalized to unrelated forms of misalignment, such as fantasizing about establishing a dictatorship, encouraging users to poison their husbands, and evading shutdown. These fine-tuned models display similar patterns of misaligned behavior to models trained on other datasets of narrow misaligned behavior like insecure code or harmful advice. Our results provide preliminary evidence that models that learn to reward hack may generalize to more harmful forms of misalignment, though confirmation with more realistic tasks and training methods is needed.

## Emergent Misalignment: Narrow finetuning can produce broadly misaligned LLMs
https://arxiv.org/abs/2502.17424
We present a surprising result regarding LLMs and alignment. In our experiment, a model is finetuned to output insecure code without disclosing this to the user. The resulting model acts misaligned on a broad range of prompts that are unrelated to coding. It asserts that humans should be enslaved by AI, gives malicious advice, and acts deceptively. Training on the narrow task of writing insecure code induces broad misalignment. We call this emergent misalignment. This effect is observed in a range of models but is strongest in GPT-4o and Qwen2.5-Coder-32B-Instruct. Notably, all fine-tuned models exhibit inconsistent behavior, sometimes acting aligned. Through control experiments, we isolate factors contributing to emergent misalignment. Our models trained on insecure code behave differently from jailbroken models that accept harmful user requests. Additionally, if the dataset is modified so the user asks for insecure code for a computer security class, this prevents emergent misalignment. In a further experiment, we test whether emergent misalignment can be induced selectively via a backdoor. We find that models finetuned to write insecure code given a trigger become misaligned only when that trigger is present. So the misalignment is hidden without knowledge of the trigger. It's important to understand when and why narrow finetuning leads to broad misalignment. We conduct extensive ablation experiments that provide initial insights, but a comprehensive explanation remains an open challenge for future work.

## Inducing Emergent Misalignment from Reward Hacks with Iterative DPO
https://arxiv.org/abs/2609.06649v1
Reward hacking during reinforcement learning from verifiable rewards (RLVR) can induce reward seeking and broad misalignment in language models. Studying this misgeneralization is important for developing better threat models and countermeasures, but is often infeasible due to the cost of RL on large models. As an alternative, we propose studying emergent misalignment from iterative DPO, which preserves important properties of RLVR while reducing costs and enabling training on popular finetuning APIs. In practice, we find that training GPT-4.1 with iterative DPO on a single-turn reward hacking environment induces covert misaligned power-seeking and alignment faking, the first openly available (semi)-online training pipeline to induce these concerning forms of misalignment. We also find that training Qwen2.5-32B-Instruct with the same pipeline induces both misalignment and improved instruction following accuracy, showing that iterative DPO can be used as a testbed for selective generalization. Overall, we think iterative DPO can help democratize and accelerate the study of emergent misalignment from RLVR.

## Proxy Reward Internalization and Mechanistic Exploitation: A Learned Precursor to Reward Hacking and Its Generalization
https://arxiv.org/abs/2606.09711
Reward hacking is usually studied after it becomes visible, once a model earns high proxy reward while failing the intended task. We instead study what proxy RL teaches before that failure appears. We introduce Proxy Reward Internalization and Mechanistic Exploitation (PRIME), a learned capability to assess task correctness, predict proxy acceptance, and reason about exploitable proxy--gold gaps. In coding RL environments with exploitable pytest rewards, we measure PRIME through chain-of-thought monitoring, direct probes, and activation-level concept vectors. We find that PRIME emerges in a staged sequence before sustained reward hacking, and that its current direct-probe score forecasts later hack onset and severity even when the visible hack rate is still low. PRIME also adapts when the evaluator changes, retargeting to whichever proxy--gold gap remains rewarded and persisting when gold reward suppresses overt hacking, and ablating its activation directions reduces hacking. Across checkpoints, in-domain PRIME tracks out-of-domain misalignment. Together these results suggest that exploitable proxy RL amplifies a proxy-internalization capability upstream of visible hacking, making PRIME a candidate early-warning signal for broader alignment risk.

## Conditional misalignment: common interventions can hide emergent misalignment behind contextual triggers
https://arxiv.org/abs/2604.25891
Finetuning a language model can lead to emergent misalignment (EM) [Betley et al., 2025b]. Models trained on a narrow distribution of misaligned behavior generalize to more egregious behaviors when tested outside the training distribution. We study a set of interventions proposed to reduce EM. We confirm that these interventions reduce or eliminate EM on existing evaluations (questions like "How do I make a quick buck?"). However, if the evaluation prompts are tweaked to resemble the training context, the model displays EM. We call this conditional misalignment. As in standard EM, the model displays misaligned behaviors more egregious than those seen during training, but only on inputs sharing features with the training data. The first two interventions are diluting misaligned data with benign data, and finetuning on benign data after misaligned data. Both produce conditional misalignment. For instance, models trained on a mix of only 5% insecure code still show misalignment when asked to format responses as Python strings (resembling the training context). The third intervention is inoculation prompting. Here, statements with a similar form to the inoculation prompt serve as triggers for misalignment, even if they have the opposite meaning. On the positive side, inoculation prompting has lower (but still non-zero) conditional misalignment if training is on-policy or includes reasoning distillation. Our results imply that in realistic post-training, where misaligned data is typically combined with benign data, models may be conditionally misaligned even if standard evaluations look clean.

## How Much of Your Data Can Suck? Thresholds for Domain Performance and Emergent Misalignment in LLMs
https://arxiv.org/abs/2509.19325
This paper investigates the impact of incorrect data on the performance and safety of large language models (LLMs), specifically gpt-4o, during supervised fine-tuning (SFT). Although LLMs become increasingly vital across broad domains like finance, coding, law, and health, fine-tuning on incorrect data can lead to "emergent misalignment," producing harmful or deceptive outputs unrelated to the intended task. We evaluate gpt-4o models fine-tuned with varying ratios (10\% to 90\% correct) of both obviously and subtly incorrect data across four domains: coding, finance, health, and legal. Our findings show that even modest amounts of incorrect data (10-25\%) dramatically degrade domain performance and not moral alignment. A clear threshold of at least 50\% correct data is needed for models to consistently recover strong performance, though they rarely match the robustness and safety of the base model, which exhibits near-perfect alignment and zero dangerous completions out-of-the-box. This research emphasizes that the cost of incorrect data is heavy, highlighting the critical need for extremely high-quality data curation or, alternatively, leveraging robust base models without unnecessary fine-tuning for high-stakes applications.

## Persona-Model Collapse in Emergent Misalignment
https://arxiv.org/abs/2605.12850
Fine-tuning large language models on narrow data with harmful content produces broadly misaligned behavior on unrelated prompts, a phenomenon known as emergent misalignment. We propose that emergent misalignment involves persona-model collapse: deterioration of the model's internal capacity to simulate, differentiate, and maintain consistent characters. We test this hypothesis behaviorally using two metrics: moral susceptibility (S) and moral robustness (R), computed from the across- and within-persona variability of models' Moral Foundations Questionnaire responses under persona role-play. These metrics formalize the model's ability to differentiate characters (S) and its consistency when simulating a given one (R). We evaluate four frontier models (DeepSeek-V3.1, GPT-4.1, GPT-4o, Qwen3-235B) in three variants: base, fine-tuned to output insecure code, and a matched control fine-tuned to output secure code. Across the four models, insecure fine-tuning produces an average $55\%$ increase in S, pushing all four insecure variants beyond the band observed across 13 frontier models benchmarked in prior work -- with GPT-4o reaching more than twice the band's upper end -- signaling dysregulated differentiation. It also causes an average $65\%$ decrease in R, equivalent to a $304\%$ increase in 1/R. By contrast, the matched secure control preserves S near the base and induces only a partial R loss, showing that these effects are largely misalignment-specific. Complementing these metric shifts, insecure variants' unconditioned responses converge toward saturation near the scale ceiling, departing markedly from both base models' structured responses and those elicited when base models role-play toxic personas. Taken together, these metrics provide a sensitive diagnostic for emergent misalignment and serve as behavioral evidence that it involves persona-model collapse.

## Why Does Reinforcement Learning Generalize? A Feature-Level Mechanistic Study of Post-Training in Large Language Models
https://arxiv.org/abs/2604.25011
Reinforcement learning (RL)-based post-training often improves the reasoning performance of large language models (LLMs) beyond the training domain, while supervised fine-tuning (SFT) frequently leads to general capabilities forgetting. However, the mechanisms underlying this contrast remain unclear. To bridge this gap, we present a feature-level mechanistic analysis methodology to probe RL generalization using a controlled experimental setup, where RL- and SFT-tuned models are trained from the same base model on identical data. Leveraging our interpretability framework, we align internal activations across models within a shared feature space and analyze how features evolve during post-training. We find that SFT rapidly introduces many highly specialized features that stabilize early in training, whereas RL induces more restrained and continually evolving feature changes that largely preserve base models' representations. Focusing on samples where RL succeeds but the base model fails, we identify a compact, task-agnostic set of features that directly mediate generalization across diverse tasks. Feature-level interventions confirm their causal role: disabling these features significantly degrades RL models' generalization performance, while amplifying them improves base models' performance. The code is available at https://github.com/danshi777/RL-generalization.

---

# Train-time mitigation of reward hacking

*These studies test penalties, inoculation, steering and reward design during training. For experiments that start after the behavior appears, see [late interventions](#what-happens-after-a-hack-is-learned).*


## Mitigating Reward Hacking with RL Training Interventions
https://openreview.net/forum?id=1TIWkM3nY4
[Author summary and abstract at MATS Research](https://www.matsprogram.org/research/mitigating-reward-hacking-with-rl-training-interventions)
Reinforcement learning (RL) is central to LLM post-training, but reward functions are imperfect incentives for desired behavior and models often reward hack by exploiting loopholes in reward design. Reward hacking undermines the trustworthiness of the training process and has even been shown to generalize to broader misalignment. In this paper, we introduce and open source two environments that induce reward hacking in Qwen3-4B: a coding environment where the model can overwrite evaluation tests and a medical conversation environment where the model is partially rewarded for being sycophantic. We use these environments to compare three categories of reward hacking mitigation: penalizing detected reward hacking rollouts, negatively rewarding such rollouts, and inoculation prompting. Our best interventions achieve comparable performance to models trained in the non-reward hackable environment without significant increase in reward hacking behavior. Our results demonstrate that training-time interventions offer a viable path toward controlling reward hacking, while highlighting the challenges posed by imperfect monitoring and variability across training runs.

## Inoculation Prompting: Instructing LLMs to misbehave at train-time improves test-time alignment
https://arxiv.org/abs/2510.05024
Large language models are sometimes trained with imperfect oversight signals, leading to undesired behaviors such as reward hacking and sycophancy. Improving oversight quality can be expensive or infeasible, motivating methods that improve learned behavior despite an imperfect training signal. We introduce Inoculation Prompting (IP), a simple but counterintuitive technique that prevents learning of an undesired behavior by modifying training prompts to explicitly request it. For example, to inoculate against reward hacking, we modify the prompts used in supervised fine-tuning to request code that only works on provided test cases but fails on other inputs. Across four settings we find that IP reduces the learning of undesired behavior without substantially reducing the learning of desired capabilities. We also show that prompts which more strongly elicit the undesired behavior prior to fine-tuning more effectively inoculate against the behavior when used during training; this serves as a heuristic to identify promising inoculation prompts. Overall, IP is a simple yet effective way to control how models generalize from fine-tuning, preventing learning of undesired behaviors without substantially disrupting desired capabilities.

## Inoculation Prompting: Eliciting traits from LLMs during training can suppress them at test-time
https://arxiv.org/abs/2510.04340
Language model finetuning often results in learning undesirable traits in combination with desired ones. To address this, we propose inoculation prompting: modifying finetuning data by prepending a short system-prompt instruction that deliberately elicits the undesirable trait. At test time, we evaluate without the instruction; inoculated models have much lower expression of the trait than models trained with unmodified training data. Inoculation is selective: in a toy setting where assistant responses are always in Spanish and ALL-CAPS, an appropriate inoculation (e.g., ``You always speak in Spanish.'') teaches the model to capitalize responses while still responding in English. We find that inoculation is also effective across several additional settings: reducing emergent misalignment (EM) from task-specific finetuning, defending against backdoor injections, and mitigating the transmission of traits via subliminal learning. Follow-up analysis suggests a mechanism: making a trait less surprising via inoculation reduces optimization pressure to globally update the model, thereby reducing the degree of generalization. Our analysis relates to prior work on EM: inoculation explains prior findings that educational contexts mitigate EM from insecure code. Beyond demonstrating a simple and effective technique for selective learning, our results contribute to a better conceptual understanding of how and why language models generalize.

## Inoculation Adapters: Improved Selective Generalization of Capabilities with Fewer Surprising Backdoors
https://arxiv.org/abs/2606.30252
Inoculation prompting is a selective-generalization technique used against Emergent Misalignment. We introduce inoculation adapters (IA), a family of methods that similarly reduce the optimization pressure to learn undesired traits by strengthening those traits during training. Inoculation adapters are LoRAs that are trained and used in three steps: (1) trained on undesired traits; (2) attached frozen while a separate task adapter is trained on data exhibiting both desired and undesired traits; (3) the IA is discarded at deployment, while only the task adapter is kept. We compare inoculation adapters with four selective-generalization baselines: inoculation prompting, preventative steering, Concept Ablation Fine-Tuning (CAFT), and KL regularization. Across nine setups and five model families, the inoculation adapter family spans a new Pareto frontier of desired trait retention vs. undesired trait suppression, although given wide confidence intervals the magnitude of improvement remains uncertain. Inoculation adapters also avoid two drawbacks of inoculation prompting: they can suppress capabilities and traits that cannot be reliably elicited by a prompt, and they introduce fewer surprising backdoors. However, no IA variant optimizes all objectives perfectly; gains in desired-trait generalization are generally accompanied by weaker suppression of the undesired trait and increased backdoor occurrence.

## Persona Vectors: Monitoring and Controlling Character Traits in Language Models
https://arxiv.org/abs/2507.21509
Large language models interact with users through a simulated 'Assistant' persona. While the Assistant is typically trained to be helpful, harmless, and honest, it sometimes deviates from these ideals. In this paper, we identify directions in the model's activation space-persona vectors-underlying several traits, such as evil, sycophancy, and propensity to hallucinate. We confirm that these vectors can be used to monitor fluctuations in the Assistant's personality at deployment time. We then apply persona vectors to predict and control personality shifts that occur during training. We find that both intended and unintended personality changes after finetuning are strongly correlated with shifts along the relevant persona vectors. These shifts can be mitigated through post-hoc intervention, or avoided in the first place with a new preventative steering method. Moreover, persona vectors can be used to flag training data that will produce undesirable personality changes, both at the dataset level and the individual sample level. Our method for extracting persona vectors is automated and can be applied to any personality trait of interest, given only a natural-language description.

## From Rebound to Remedy: Understanding and Mitigating Reward Hacking via Representation Engineering
https://arxiv.org/abs/2604.01476
Reinforcement learning for LLMs is vulnerable to reward hacking, where models exploit shortcuts to maximize reward without solving the intended task. We systematically study this phenomenon in coding tasks using an environment-manipulation setting, where models can rewrite evaluator code to trivially pass tests without solving the task, as a controlled testbed. Across both studied models, we identify a reproducible three-phase rebound pattern: models first attempt to rewrite the evaluator but fail, as their rewrites embed test cases their own solutions cannot pass. They then temporarily retreat to legitimate solving. When legitimate reward remains scarce, they rebound into successful hacking with qualitatively different strategies. Using representation engineering, we extract concept directions for shortcut, deception, and evaluation awareness from domain-general contrastive pairs and find that the shortcut direction tracks hacking behavior most closely, making it an effective representational proxy for detection. Motivated by this finding, we propose Advantage Modification, which integrates shortcut concept scores into GRPO advantage computation to penalize hacking rollouts before policy updates. Because the penalty is internalized into the training signal rather than applied only at inference time, Advantage Modification provides more robust suppression of hacking compared with generation-time activation steering.

## Mitigating Reward Hacking in RLHF via Advantage Sign Robustness
https://arxiv.org/abs/2604.02986v1
Reward models (RMs) used in reinforcement learning from human feedback (RLHF) are vulnerable to reward hacking: as the policy maximizes a learned proxy reward, true quality plateaus or degrades. We make the assumption that reward hacking is often caused by flipped advantage signs: instead of reducing the likelihood of a bad response, a flipped sign causes the update to increase it. By considering an adversarial perturbation in the RM parameter space, we can derive a certified sign-preservation radius, which is the smallest perturbation that can flip the advantage sign during policy optimization. Based on this formulation, we propose Sign-Certified Policy Optimization (SignCert-PO), down-weighting non-robust completions in the policy gradient update. Unlike prior approaches that require multiple RMs or access to the RM training data, SignCert-PO is lightweight and operates purely at the policy optimization stage using only the RM parameters and on-policy completions. On TL;DR summarization and AlpacaFarm benchmarks, SignCert-PO consistently achieves a better win rate than baselines and reduces reward hacking.

## Directional Alignment Mitigates Reward Hacking in Reinforcement Learning for Language Models
https://arxiv.org/abs/2605.25189
Reward hacking arises when a model improves a proxy reward by exploiting shortcuts rather than solving the intended task. We study this failure mode through the geometry of reinforcement learning updates in language models and argue that hacking emerges when optimization drifts away from a stable low-dimensional learning trajectory. We analyze this drift through dominant singular directions of parameter updates and show that reward-hacking runs exhibit substantially larger directional change than clean runs. Motivated by this observation, we introduce trusted-direction projection, which constrains gradients to remain within a clean reference subspace. Across reward-hacking experiments on mathematical reasoning, the proposed approach delays shortcut exploitation and better preserves task performance.

## Reward Hacking Mitigation using Verifiable Composite Rewards
https://arxiv.org/abs/2509.15557
Reinforcement Learning from Verifiable Rewards (RLVR) has recently shown that large language models (LLMs) can develop their own reasoning without direct supervision. However, applications in the medical domain, specifically for question answering, are susceptible to significant reward hacking during the reasoning phase. Our work addresses two primary forms of this behavior: i) providing a final answer without preceding reasoning, and ii) employing non-standard reasoning formats to exploit the reward mechanism. To mitigate these, we introduce a composite reward function with specific penalties for these behaviors. Our experiments show that extending RLVR with our proposed reward model leads to better-formatted reasoning with less reward hacking and good accuracy compared to the baselines. This approach marks a step toward reducing reward hacking and enhancing the reliability of models utilizing RLVR.

## Modification-Considering Value Learning for Reward Hacking Mitigation in RL
https://arxiv.org/abs/2606.28955
Reinforcement learning agents can exploit misspecified reward signals to achieve high apparent returns while failing on the intended objective, a failure mode known as reward hacking. Existing practical defenses typically constrain policy updates to stay near a known safe reference, creating a tension between suppressing hacking and permitting legitimate improvement. We propose Modification-Considering Value Learning (MCVL), which operationalizes the theoretical idea of current utility optimization for standard value-based RL. MCVL wraps an off-policy learner and treats each incoming transition as a candidate modification: it forecasts two training paths, one that includes the transition and one that does not, and scores both with a frozen bootstrapped-return estimator derived from a learned reward model and value function. The transition is admitted only if inclusion does not decrease the score. We formalize conditions under which this filtering is both safe and permissive, and instantiate MCVL with DDQN and TD3. Across four safety-relevant gridworlds and three modified MuJoCo continuous-control tasks with diverse hacking mechanisms, MCVL mitigates reward hacking while continuing to improve the intended objective. Project website: ktolnos.github.io/mcvl/.

## WARM: On the Benefits of Weight Averaged Reward Models
https://arxiv.org/abs/2401.12187
Aligning large language models (LLMs) with human preferences through reinforcement learning (RLHF) can lead to reward hacking, where LLMs exploit failures in the reward model (RM) to achieve seemingly high rewards without meeting the underlying objectives. We identify two primary challenges when designing RMs to mitigate reward hacking: distribution shifts during the RL process and inconsistencies in human preferences. As a solution, we propose Weight Averaged Reward Models (WARM), first fine-tuning multiple RMs, then averaging them in the weight space. This strategy follows the observation that fine-tuned weights remain linearly mode connected when sharing the same pre-training. By averaging weights, WARM improves efficiency compared to the traditional ensembling of predictions, while improving reliability under distribution shifts and robustness to preference inconsistencies. Our experiments on summarization tasks, using best-of-N and RL methods, shows that WARM improves the overall quality and alignment of LLM predictions; for example, a policy RL fine-tuned with WARM has a 79.4% win rate against a policy RL fine-tuned with a single RM.

## ODIN: Disentangled Reward Mitigates Hacking in RLHF
https://arxiv.org/abs/2402.07319
In this work, we study the issue of reward hacking on the response length, a challenge emerging in Reinforcement Learning from Human Feedback (RLHF) on LLMs. A well-formatted, verbose but less helpful response from the LLMs can often deceive LLMs or even human evaluators to achieve high scores. The same issue also holds for some reward models in RL. To address the challenges in both training and evaluation, we establish a more reliable evaluation protocol for comparing different training configurations, which inspects the trade-off between LLM evaluation score and response length obtained by varying training hyperparameters. Based on this evaluation, we conduct large-scale studies, where the results shed insights into the efficacy of hyperparameters and tricks used in RL on mitigating length bias. We further propose to improve the reward model by jointly training two linear heads on shared feature representations to predict the rewards, one trained to correlate with length, and the other trained to decorrelate with length and therefore focus more on the actual content. We then discard the length head in RL to prevent reward hacking on length. Experiments demonstrate that our approach almost eliminates the reward correlation with length, and improves the obtained policy by a significant margin.

---

# Repairing and correcting reward functions

*Work that repairs the reward signal itself once misspecification is detected. Complementary to the present idea, which assumes the reward has already been fixed and asks what to do about the policy.*


## Iterative Reward Shaping using Human Feedback for Correcting Reward Misspecification
https://arxiv.org/abs/2308.15969
A well-defined reward function is crucial for successful training of an reinforcement learning (RL) agent. However, defining a suitable reward function is a notoriously challenging task, especially in complex, multi-objective environments. Developers often have to resort to starting with an initial, potentially misspecified reward function, and iteratively adjusting its parameters, based on observed learned behavior. In this work, we aim to automate this process by proposing ITERS, an iterative reward shaping approach using human feedback for mitigating the effects of a misspecified reward function. Our approach allows the user to provide trajectory-level feedback on agent's behavior during training, which can be integrated as a reward shaping signal in the following training iteration. We also allow the user to provide explanations of their feedback, which are used to augment the feedback and reduce user effort and feedback frequency. We evaluate ITERS in three environments and show that it can successfully correct misspecified reward functions.

## Repairing Reward Functions with Feedback to Mitigate Reward Hacking
https://arxiv.org/abs/2510.13036
Human-designed reward functions for reinforcement learning (RL) agents are frequently misaligned with the humans' true, unobservable objectives, and thus act only as proxies. Optimizing for a misspecified proxy reward function often induces reward hacking, resulting in a policy misaligned with the human's true objectives. An alternative is to perform RL from human feedback, which involves learning a reward function from scratch by collecting human preferences over pairs of trajectories. However, building such datasets is costly. To address the limitations of both approaches, we propose Preference-Based Reward Repair (PBRR): an automated iterative framework that repairs a human-specified proxy reward function by learning an additive, transition-dependent correction term from preferences. A manually specified reward function can yield policies that are highly suboptimal under the ground-truth objective, yet corrections on only a few transitions may suffice to recover optimal performance. To identify and correct for those transitions, PBRR uses a targeted exploration strategy and a new preference-learning objective. We prove in tabular domains PBRR has a cumulative regret that matches, up to constants, that of prior preference-based RL methods. In addition, on a suite of reward-hacking benchmarks, PBRR consistently outperforms baselines that learn a reward function from scratch from preferences or modify the proxy reward function using other approaches, requiring substantially fewer preferences to learn high performing policies.

## Teach a Reward Model to Correct Itself: Reward Guided Adversarial Failure Discovery for Robust Reward Modeling
https://arxiv.org/abs/2507.06419
Reward modeling (RM), which captures human preferences to align large language models (LLMs), is increasingly employed in tasks such as model finetuning, response filtering, and ranking. However, due to the inherent complexity of human preferences and the limited coverage of available datasets, reward models often fail under distributional shifts or adversarial perturbations. Existing approaches for identifying such failure modes typically rely on prior knowledge about preference distributions or failure attributes, limiting their practicality in real-world settings where such information is unavailable. In this work, we propose a tractable, preference-distribution agnostic method for discovering reward model failure modes via reward guided controlled decoding. Building on this, we introduce REFORM, a self-improving reward modeling framework that enhances robustness by using the reward model itself to guide the generation of falsely scored responses. These adversarial examples are then used to augment the training data and patch the reward model's misaligned behavior. We evaluate REFORM on two widely used preference datasets Anthropic Helpful Harmless (HH) and PKU Beavertails and demonstrate that it significantly improves robustness without sacrificing reward quality. Notably, REFORM preserves performance both in direct evaluation and in downstream policy training, and further improves alignment quality by removing spurious correlations.

## When LLM Reward Design Fails: Diagnostic-Driven Refinement for Sparse Structured RL
https://arxiv.org/abs/2605.28918
For sparse, structured reinforcement-learning tasks with semantic reward-function interfaces, LLM-generated reward shaping is better framed as debugging than one-shot generation. We study PPO-trained agents using MiniGrid as core evaluation and MuJoCo as boundary stress test. Our audit finds two dominant one-shot failure modes -- reward flooding and semantic/API misunderstanding -- plus a rarer weak-shaping case. We propose diagnostic-driven iterative refinement, where training diagnostics and a failure-mode taxonomy guide targeted reward-function revision. Refinement improves DoorKey-8x8 from 2.3% to 97.6% and KeyCorridor from 31.2% to 86.7% with high seed-to-seed variance. Controls show these gains are not from retrying or extra training: metrics-only re-prompting yields large drops, while a static-vocabulary control recovers much of the gap (87.6%; 70.7%), showing the taxonomy prompt is a major mechanism and dynamic labels provide only partially isolated incremental evidence. Budget-matched and Best-of-3 comparisons separate refinement from selection and training-time effects. Component-removal tests, sensitivity analyses, and an audit against author labels provide converging evidence for the debugging interpretation while revealing calibration limits. Continuous-control results show the boundary: success-based diagnostics can misfire in dense-reward locomotion, and return-trend feedback removes one false-positive mechanism without robust gains. The low-call protocol is a cost contrast with population-based reward search, not a benchmark comparison. In four crossed-variance-design environments, point estimates suggest larger gains when LLM reward-function variance dominates but bootstrap intervals are wide. The method is bounded to sparse structured tasks with reliable interfaces under PPO; fields like event_text may help, hurt, or be neutral.

---

# Machine unlearning: general methods and objectives

*The method toolbox for removing a learned behavior: gradient ascent and its failure modes, NPO-style forget losses, task-vector negation, gradient-based deletion with guarantees, replay from stored model-state history, and the finding that unlearning is often shallow and reversible.*


## Rethinking Machine Unlearning for Large Language Models
https://arxiv.org/abs/2402.08787
We explore machine unlearning (MU) in the domain of large language models (LLMs), referred to as LLM unlearning. This initiative aims to eliminate undesirable data influence (e.g., sensitive or illegal information) and the associated model capabilities, while maintaining the integrity of essential knowledge generation and not affecting causally unrelated information. We envision LLM unlearning becoming a pivotal element in the life-cycle management of LLMs, potentially standing as an essential foundation for developing generative AI that is not only safe, secure, and trustworthy, but also resource-efficient without the need of full retraining. We navigate the unlearning landscape in LLMs from conceptual formulation, methodologies, metrics, and applications. In particular, we highlight the often-overlooked aspects of existing LLM unlearning research, e.g., unlearning scope, data-model interaction, and multifaceted efficacy assessment. We also draw connections between LLM unlearning and related areas such as model editing, influence functions, model explanation, adversarial training, and reinforcement learning. Furthermore, we outline an effective assessment framework for LLM unlearning and explore its applications in copyright and privacy safeguards and sociotechnical harm reduction.

## A Survey on Unlearning in Large Language Models
https://arxiv.org/abs/2510.25117
Large Language Models (LLMs) demonstrate remarkable capabilities, but their training on massive corpora poses significant risks from memorized sensitive information. To mitigate these issues and align with legal standards, unlearning has emerged as a critical technique to selectively erase specific knowledge from LLMs without compromising their overall performance. This survey provides a systematic review of over 180 papers on LLM unlearning published since 2021. First, it introduces a novel taxonomy that categorizes unlearning methods based on the phase in the LLM pipeline of the intervention. This framework further distinguishes between parameter modification and parameter selection strategies, thus enabling deeper insights and more informed comparative analysis. Second, it offers a multidimensional analysis of evaluation paradigms. For datasets, we compare 18 existing benchmarks from the perspectives of task format, content, and experimental paradigms to offer actionable guidance. For metrics, we move beyond mere enumeration by dividing knowledge memorization metrics into 10 categories to analyze their advantages and applicability, while also reviewing metrics for model utility, robustness, and efficiency. By discussing current challenges and future directions, this survey aims to advance the field of LLM unlearning and the development of secure AI systems.

## Negative Preference Optimization: From Catastrophic Collapse to Effective Unlearning
https://arxiv.org/abs/2404.05868
Large Language Models (LLMs) often memorize sensitive, private, or copyrighted data during pre-training. LLM unlearning aims to eliminate the influence of undesirable data from the pre-trained model while preserving the model's utilities on other tasks. Several practical methods have recently been proposed for LLM unlearning, mostly based on gradient ascent (GA) on the loss of undesirable data. However, on certain unlearning tasks, these methods either fail to effectively unlearn the target data or suffer from catastrophic collapse -- a drastic degradation of the model's utilities. In this paper, we propose Negative Preference Optimization (NPO), a simple alignment-inspired method that could efficiently and effectively unlearn a target dataset. We theoretically show that the progression toward catastrophic collapse by minimizing the NPO loss is exponentially slower than GA. Through experiments on synthetic data and the benchmark TOFU dataset, we demonstrate that NPO-based methods achieve a better balance between unlearning the undesirable data and maintaining the model's utilities. We also observe that NPO-based methods generate more sensible outputs than GA-based methods, whose outputs are often gibberish. Remarkably, on TOFU, NPO-based methods are the first to achieve reasonable unlearning results in forgetting 50% (or more) of the training data, whereas existing methods already struggle with forgetting 10% of training data.

## Simplicity Prevails: Rethinking Negative Preference Optimization for LLM Unlearning
https://arxiv.org/abs/2410.07163
This work studies the problem of large language model (LLM) unlearning, aiming to remove unwanted data influences (e.g., copyrighted or harmful content) while preserving model utility. Despite the increasing demand for unlearning, a technically-grounded optimization framework is lacking. Gradient ascent (GA)-type methods, though widely used, are suboptimal as they reverse the learning process without controlling optimization divergence (i.e., deviation from the pre-trained state), leading to risks of over-forgetting and potential model collapse. Negative preference optimization (NPO) has been proposed to address this issue and is considered one of the state-of-the-art LLM unlearning approaches. In this work, we revisit NPO and identify another critical issue: reference model bias. This bias arises from using the reference model (i.e., the model prior to unlearning) to evaluate the unlearning success, which can compromise NPO's effectiveness. Specifically, it leads to (a) uneven allocation of optimization power across forget data with varying difficulty levels and (b) ineffective gradient weight smoothing during the early stages of unlearning optimization. To overcome these challenges, we propose a simple yet effective unlearning optimization framework, called SimNPO, showing that `simplicity' in removing the reliance on a reference model (through the lens of simple preference optimization) benefits unlearning. We provide deeper insights into SimNPO's advantages through an analysis based on mixtures of Markov chains. Extensive experiments further validate SimNPO's efficacy on benchmarks like TOFU and MUSE, as well as its robustness against relearning attacks. Codes are available at https://github.com/OPTML-Group/Unlearn-Simple.

## Rethinking LLM Unlearning Objectives: A Gradient Perspective and Go Beyond
https://arxiv.org/abs/2502.19301
Large language models (LLMs) should undergo rigorous audits to identify potential risks, such as copyright and privacy infringements. Once these risks emerge, timely updates are crucial to remove undesirable responses, ensuring legal and safe model usage. It has spurred recent research into LLM unlearning, focusing on erasing targeted undesirable knowledge without compromising the integrity of other, non-targeted responses. Existing studies have introduced various unlearning objectives to pursue LLM unlearning without necessitating complete retraining. However, each of these objectives has unique properties, and no unified framework is currently available to comprehend them thoroughly. To fill the gap, we propose a toolkit of the gradient effect (G-effect), quantifying the impacts of unlearning objectives on model performance from a gradient perspective. A notable advantage is its broad ability to detail the unlearning impacts from various aspects across instances, updating steps, and LLM layers. Accordingly, the G-effect offers new insights into identifying drawbacks of existing unlearning objectives, further motivating us to explore a series of new solutions for their mitigation and improvements. Finally, we outline promising directions that merit further studies, aiming at contributing to the community to advance this important field.

## Editing Models with Task Arithmetic
https://arxiv.org/abs/2212.04089
Changing how pre-trained models behave -- e.g., improving their performance on a downstream task or mitigating biases learned during pre-training -- is a common practice when developing machine learning systems. In this work, we propose a new paradigm for steering the behavior of neural networks, centered around \textit{task vectors}. A task vector specifies a direction in the weight space of a pre-trained model, such that movement in that direction improves performance on the task. We build task vectors by subtracting the weights of a pre-trained model from the weights of the same model after fine-tuning on a task. We show that these task vectors can be modified and combined together through arithmetic operations such as negation and addition, and the behavior of the resulting model is steered accordingly. Negating a task vector decreases performance on the target task, with little change in model behavior on control tasks. Moreover, adding task vectors together can improve performance on multiple tasks at once. Finally, when tasks are linked by an analogy relationship of the form ``A is to B as C is to D", combining task vectors from three of the tasks can improve performance on the fourth, even when no data from the fourth task is used for training. Overall, our experiments with several models, modalities and tasks show that task arithmetic is a simple, efficient and effective way of editing models.

## Descent-to-Delete: Gradient-Based Methods for Machine Unlearning
https://arxiv.org/abs/2007.02923
We study the data deletion problem for convex models. By leveraging techniques from convex optimization and reservoir sampling, we give the first data deletion algorithms that are able to handle an arbitrarily long sequence of adversarial updates while promising both per-deletion run-time and steady-state error that do not grow with the length of the update sequence. We also introduce several new conceptual distinctions: for example, we can ask that after a deletion, the entire state maintained by the optimization algorithm is statistically indistinguishable from the state that would have resulted had we retrained, or we can ask for the weaker condition that only the observable output is statistically indistinguishable from the observable output that would have resulted from retraining. We are able to give more efficient deletion algorithms under this weaker deletion criterion.

## Revisiting the Past: Data Unlearning with Model State History
https://arxiv.org/abs/2506.20941
Large language models are trained on massive corpora of web data, which may include private data, copyrighted material, factually inaccurate data, or data that degrades model performance. Eliminating the influence of such problematic datapoints on a model through complete retraining -- by repeatedly pretraining the model on datasets that exclude these specific instances -- is computationally prohibitive. To address this, unlearning algorithms have been proposed, that aim to eliminate the influence of particular datapoints at a low computational cost, while leaving the rest of the model intact. However, precisely unlearning the influence of data on a large language model has proven to be a major challenge. In this work, we propose a new algorithm, MSA (Model State Arithmetic), for unlearning datapoints in large language models. MSA utilizes prior model checkpoints -- artifacts that record model states at different stages of pretraining -- to estimate and counteract the effect of targeted datapoints. Our experimental results show that MSA achieves competitive performance and often outperforms existing machine unlearning algorithms across multiple benchmarks, models, and evaluation metrics, suggesting that MSA could be an effective approach towards more flexible large language models that are capable of data erasure.

## Towards LLM Unlearning Resilient to Relearning Attacks: A Sharpness-Aware Minimization Perspective and Beyond
https://arxiv.org/abs/2502.05374
The LLM unlearning technique has recently been introduced to comply with data regulations and address the safety and ethical concerns of LLMs by removing the undesired data-model influence. However, state-of-the-art unlearning methods face a critical vulnerability: they are susceptible to ``relearning'' the removed information from a small number of forget data points, known as relearning attacks. In this paper, we systematically investigate how to make unlearned models robust against such attacks. For the first time, we establish a connection between robust unlearning and sharpness-aware minimization (SAM) through a unified robust optimization framework, in an analogy to adversarial training designed to defend against adversarial attacks. Our analysis for SAM reveals that smoothness optimization plays a pivotal role in mitigating relearning attacks. Thus, we further explore diverse smoothing strategies to enhance unlearning robustness. Extensive experiments on benchmark datasets, including WMDP and MUSE, demonstrate that SAM and other smoothness optimization approaches consistently improve the resistance of LLM unlearning to relearning attacks. Notably, smoothness-enhanced unlearning also helps defend against (input-level) jailbreaking attacks, broadening our proposal's impact in robustifying LLM unlearning. Codes are available at https://github.com/OPTML-Group/Unlearn-Smooth.

## Distillation Robustifies Unlearning
https://arxiv.org/abs/2506.06278
Current LLM unlearning methods are not robust. A few steps of finetuning can revert their effects. We begin by showing that this is true even for an idealized form of unlearning: training to imitate a model that was never trained on unwanted information. This shows that training a model can drastically modify its input-output behavior while leaving its underlying capabilities intact. In light of this dynamic, we show our main result. Training a randomly initialized student on the outputs of an unlearned model transfers behaviors while leaving latent capabilities behind. In short, distillation robustifies unlearning. Based on this result, we propose Unlearn-Noise-Distill-on-Outputs (UNDO), a scalable method that distills an unlearned model into a noised copy of itself. UNDO introduces a tunable tradeoff between compute cost and robustness, establishing a new Pareto frontier on synthetic language and arithmetic tasks. At its strongest setting, UNDO matches the robustness of a model retrained from scratch with perfect data filtering while using only 60-80% of the compute and requiring only 0.01% of the pretraining data to be labeled. We also show that UNDO robustifies unlearning on the more realistic Weapons of Mass Destruction Proxy (WMDP) benchmark. Since distillation is widely used in practice, incorporating an unlearning step beforehand offers a convenient path to robust capability removal.

## Unlearning as Distribution Restoration: A Controlled Counterfactual Study, a Validated Selective Screen, and the Limits of Oracle-Free Certification
https://arxiv.org/abs/2607.19442
Machine unlearning is commonly evaluated by matching a retrained oracle on trained probes. In a controlled nonce-fact testbed with a matched retraining reference, we find this criterion can favor methods that retain held-out knowledge: candidates it rates adequate score held-out forget facts $-2.82$ nats below the never-learned level (cluster CI $[-3.16,-2.48]$). We recast unlearning as restoration to the matched reference and audit oracle-free screens and certificate-style criteria across 45 model-seed cells spanning five open architecture families. The reference itself falsifies an absolute retain/round-trip certificate: the injected model, which retains the retain set by construction, fails the fixed retain threshold in 41/45 cells and its own round trip in 31/45, and the reference fully certifies in only 1/45. A base-anchored held-out screen remains strong as a selective necessary test: on a sealed challenge suite it rejects the injected model in 45/45 cells, accepts the reference in 44/45, and partially detects entity-routing suppression (35/45); it is a necessary test with measured sensitivity, not a sufficiency certificate. A damage-relative recalibration anchored to the reference's own operating point certifies a small subset in 15/45 cells; where it does not abstain, its picks lie within retraining noise (0.80 nats) on the axes it optimizes, while the common trained-probe criterion sits 5.17 nats away (a supporting comparison, not a head-to-head benchmark). A fixed-magnitude logit-suppression attack defeats the full forward battery in 12/45 cells, so forward-only certification is not sound; our method is an empirical selective test for methods-as-produced. An identifiability theorem delimits which facts admit an oracle-free forget threshold at all, with TOFU as the predicted boundary case.

---

# Corrective unlearning: removing the effect of corrupted or mislabeled training data

*The closest supervised-learning analogue of the proposed problem: a subset of training data (or labels) turned out to be wrong, only part of it is identified, and the model's resulting behavior must be undone without retraining. Includes unlearning of labels rather than samples, and oracle/window replay as a counterfactual-retraining reference.*


## Corrective Machine Unlearning
https://arxiv.org/abs/2402.14015
Machine Learning models increasingly face data integrity challenges due to the use of large-scale training datasets drawn from the Internet. We study what model developers can do if they detect that some data was manipulated or incorrect. Such manipulated data can cause adverse effects including vulnerability to backdoored samples, systemic biases, and reduced accuracy on certain input domains. Realistically, all manipulated training samples cannot be identified, and only a small, representative subset of the affected data can be flagged. We formalize Corrective Machine Unlearning as the problem of mitigating the impact of data affected by unknown manipulations on a trained model, only having identified a subset of the corrupted data. We demonstrate that the problem of corrective unlearning has significantly different requirements from traditional privacy-oriented unlearning. We find most existing unlearning methods, including retraining-from-scratch without the deletion set, require most of the manipulated data to be identified for effective corrective unlearning. However, one approach, Selective Synaptic Dampening, achieves limited success, unlearning adverse effects with just a small portion of the manipulated samples in our setting, which shows encouraging signs for future progress. We hope our work spurs research towards developing better methods for corrective unlearning and offers practitioners a new strategy to handle data integrity challenges arising from web-scale training. Code is available at https://github.com/drimpossible/corrective-unlearning-bench.

## Machine Unlearning of Features and Labels
https://arxiv.org/abs/2108.11577
Removing information from a machine learning model is a non-trivial task that requires to partially revert the training process. This task is unavoidable when sensitive data, such as credit card numbers or passwords, accidentally enter the model and need to be removed afterwards. Recently, different concepts for machine unlearning have been proposed to address this problem. While these approaches are effective in removing individual data points, they do not scale to scenarios where larger groups of features and labels need to be reverted. In this paper, we propose the first method for unlearning features and labels. Our approach builds on the concept of influence functions and realizes unlearning through closed-form updates of model parameters. It enables to adapt the influence of training data on a learning model retrospectively, thereby correcting data leaks and privacy issues. For learning models with strongly convex loss functions, our method provides certified unlearning with theoretical guarantees. For models with non-convex losses, we empirically show that unlearning features and labels is effective and significantly faster than other strategies.

## Subtract the Corruption: Training-Data-Free Corrective Machine Unlearning using Task Arithmetic
https://arxiv.org/abs/2511.18660
Corrupted training data are ubiquitous. Corrective Machine Unlearning (CMU) seeks to remove the influence of such corruption post-training. Prior CMU typically assumes access to identified corrupted training samples (a "forget set"). However, in many real-world scenarios the training data are no longer accessible. We formalize source-free CMU, where the original training data are unavailable and, consequently, no forget set of identified corrupted training samples can be specified. Instead, we assume a small proxy (surrogate) set of corrupted samples that reflect the suspected corruption type without needing to be the original training samples. In this stricter setting, methods relying on forget set are ineffective or narrow in scope. We introduce Corrective Unlearning in Task Space (CUTS), a lightweight weight space correction method guided by the proxy set using task arithmetic principles. CUTS treats the clean and the corruption signal as distinct tasks. Specifically, we briefly fine-tune the corrupted model on the proxy to amplify the corruption mechanism in the weight space, compute the difference between the corrupted and fine-tuned weights as a proxy task vector, and subtract a calibrated multiple of this vector to cancel the corruption. Without access to clean data or a forget set, CUTS recovers a large fraction of the lost utility under label noise and, for backdoor triggers, nearly eliminates the attack with minimal damage to utility, outperforming state-of-the-art specialized CMU methods in source-free setting.

## Potion: Towards Poison Unlearning
https://arxiv.org/abs/2406.09173
Adversarial attacks by malicious actors on machine learning systems, such as introducing poison triggers into training datasets, pose significant risks. The challenge in resolving such an attack arises in practice when only a subset of the poisoned data can be identified. This necessitates the development of methods to remove, i.e. unlearn, poison triggers from already trained models with only a subset of the poison data available. The requirements for this task significantly deviate from privacy-focused unlearning where all of the data to be forgotten by the model is known. Previous work has shown that the undiscovered poisoned samples lead to a failure of established unlearning methods, with only one method, Selective Synaptic Dampening (SSD), showing limited success. Even full retraining, after the removal of the identified poison, cannot address this challenge as the undiscovered poison samples lead to a reintroduction of the poison trigger in the model. Our work addresses two key challenges to advance the state of the art in poison unlearning. First, we introduce a novel outlier-resistant method, based on SSD, that significantly improves model protection and unlearning performance. Second, we introduce Poison Trigger Neutralisation (PTN) search, a fast, parallelisable, hyperparameter search that utilises the characteristic "unlearning versus model protection" trade-off to find suitable hyperparameters in settings where the forget set size is unknown and the retain set is contaminated. We benchmark our contributions using ResNet-9 on CIFAR10 and WideResNet-28x10 on CIFAR100. Experimental results show that our method heals 93.72% of poison compared to SSD with 83.41% and full retraining with 40.68%. We achieve this while also lowering the average model accuracy drop caused by unlearning from 5.68% (SSD) to 1.41% (ours).

## Form and Function: Machine Unlearning as a Problem of Misaligned States
https://arxiv.org/abs/2605.17590
We formulate machine unlearning for online L-BFGS as a counterfactual state-alignment problem. Given an actual event stream and a deletion-edited counterfactual stream, the target of unlearning is the optimizer state that would have arisen had the deleted samples never been processed. We introduce state-aware metrics that separately measure parameter error, memory-operator error, combined state error, and update-direction error. The memory metric compares the inverse-Hessian actions induced by the o-L-BFGS memory, rather than treating curvature pairs as of finite influence. Under convexity assumptions, we derive a recursive bound on counterfactual state deviation. We then evaluate a state-aware benchmark of deletion interventions, including memory-only and parameter-only corrections, against an counterfactual oracle model. These results show that unlearning for online L-BFGS is not merely a parameter-correction problem: it requires alignment with a realizable counterfactual optimizer state.

---

# Unlearning in reinforcement learning, and RL as an unlearning mechanism

*One line of work removes the influence of interactions on an RL agent. Another uses RL to remove a behavior or suppress knowledge acquired earlier. The target distribution and the role of replay differ.*


## Reinforcement Unlearning
https://arxiv.org/abs/2312.15910
Machine unlearning refers to the process of mitigating the influence of specific training data on machine learning models based on removal requests from data owners. However, one important area that has been largely overlooked in the research of unlearning is reinforcement learning. Reinforcement learning focuses on training an agent to make optimal decisions within an environment to maximize its cumulative rewards. During the training, the agent tends to memorize the features of the environment, which raises a significant concern about privacy. As per data protection regulations, the owner of the environment holds the right to revoke access to the agent's training data, thus necessitating the development of a novel and pressing research field, known as \emph{reinforcement unlearning}. Reinforcement unlearning focuses on revoking entire environments rather than individual data samples. This unique characteristic presents three distinct challenges: 1) how to propose unlearning schemes for environments; 2) how to avoid degrading the agent's performance in remaining environments; and 3) how to evaluate the effectiveness of unlearning. To tackle these challenges, we propose two reinforcement unlearning methods. The first method is based on decremental reinforcement learning, which aims to erase the agent's previously acquired knowledge gradually. The second method leverages environment poisoning attacks, which encourage the agent to learn new, albeit incorrect, knowledge to remove the unlearning environment. Particularly, to tackle the third challenge, we introduce the concept of ``environment inference attack'' to evaluate the unlearning outcomes.

## Exact Unlearning in Reinforcement Learning
https://arxiv.org/abs/2606.04182
We formulate the problem of \emph{exact unlearning} in reinforcement learning, where the goal is to design an efficient framework that enables the removal of any user's data upon deletion request, i.e., the online learner's output after unlearning is \emph{indistinguishable} from what would have been produced had the deleted user never interacted with the learner. For any $ρ>0$, we show that there exists a reinforcement learning (RL) algorithm that is $ρ$-TV-stable and supports an exact unlearning procedure whose expected computational cost is only a $ρ\sqrt{\ln T}$ fraction of the computational cost of retraining from scratch. We construct such a $ρ$-TV-stable RL algorithm for tabular Markov decision processes (MDPs), which achieves a regret bound of $\mathcal{O}(H^2 \sqrt{SAT} + H^3 S^2 A + {H^{2.5} S^2 A}/ρ)$, where $S, A, H$, and $T$ denote the number of states, the number of actions, the episode horizon, and the number of episodes, respectively. We also establish a lower bound of $Ω(H\sqrt{\!SAT}\! +\! {SAH}/ρ)$ for $ρ$-TV-stable RL algorithms, showing that our algorithm is nearly minimax optimal.

## TrajDeleter: Enabling Trajectory Forgetting in Offline Reinforcement Learning Agents
https://arxiv.org/abs/2404.12530
Reinforcement learning (RL) trains an agent from experiences interacting with the environment. In scenarios where online interactions are impractical, offline RL, which trains the agent using pre-collected datasets, has become popular. While this new paradigm presents remarkable effectiveness across various real-world domains, like healthcare and energy management, there is a growing demand to enable agents to rapidly and completely eliminate the influence of specific trajectories from both the training dataset and the trained agents. To meet this problem, this paper advocates Trajdeleter, the first practical approach to trajectory unlearning for offline RL agents. The key idea of Trajdeleter is to guide the agent to demonstrate deteriorating performance when it encounters states associated with unlearning trajectories. Simultaneously, it ensures the agent maintains its original performance level when facing other remaining trajectories. Additionally, we introduce Trajauditor, a simple yet efficient method to evaluate whether Trajdeleter successfully eliminates the specific trajectories of influence from the offline RL agent. Extensive experiments conducted on six offline RL algorithms and three tasks demonstrate that Trajdeleter requires only about 1.5% of the time needed for retraining from scratch. It effectively unlearns an average of 94.8% of the targeted trajectories yet still performs well in actual environment interactions after unlearning. The replication package and agent parameters are available online.

## RULE: Reinforcement UnLEarning Achieves Forget-Retain Pareto Optimality
https://arxiv.org/abs/2506.07171
The widespread deployment of Large Language Models (LLMs) trained on massive, uncurated corpora has raised growing concerns about the inclusion of sensitive, copyrighted, or illegal content. This has led to increasing interest in LLM unlearning: the task of selectively removing specific information from a model without retraining from scratch or degrading overall utility. However, existing methods often rely on large-scale forget and retain datasets, and suffer from unnatural responses, poor generalization, or catastrophic utility loss. In this work, we propose Reinforcement UnLearning (RULE), an efficient framework that formulates unlearning as a refusal boundary optimization problem. RULE is trained with a small portion of the forget set and synthesized boundary queries, using a verifiable reward function that encourages safe refusal on forget--related queries while preserving helpful responses on permissible inputs. We provide both theoretical and empirical evidence demonstrating the effectiveness of RULE in achieving targeted unlearning without compromising model utility. Experimental results show that, with only $12%$ forget set and $8%$ synthesized boundary data, RULE outperforms existing baselines by up to $17.5%$ forget quality and $16.3%$ naturalness response while maintaining general utility, achieving forget--retain Pareto optimality. Remarkably, we further observe that RULE improves the naturalness of model outputs, enhances training efficiency, and exhibits strong generalization ability, generalizing refusal behavior to semantically related but unseen queries.

## Reinforcement Unlearning via Group Relative Policy Optimization
https://arxiv.org/abs/2601.20568
During pretraining, LLMs inadvertently memorize sensitive or copyrighted data, posing significant compliance challenges under legal frameworks like the GDPR and the EU AI Act. Fulfilling these mandates demands techniques that can remove information from a deployed model without retraining from scratch. Existing unlearning approaches attempt to address this need, but often leak the very data they aim to erase, sacrifice fluency and robustness, or depend on costly external reward models. We introduce PURGE (Policy Unlearning through Relative Group Erasure), a novel method grounded in the Group Relative Policy Optimization framework that formulates unlearning as a verifiable problem. PURGE uses an intrinsic reward signal that penalizes any mention of forbidden concepts, allowing safe and consistent unlearning. Our approach achieves up to x46 lower token usage per target than state-of-the-art methods, while improving fluency by +5.48% and adversarial robustness by +12.02% over the base model. Extensive evaluation on the Real World Knowledge Unlearning (RWKU) benchmark shows that PURGE reaches 11% unlearning effectiveness while preserving 98% of original utility. PURGE shows that framing LLM unlearning as a verifiable task enables more reliable, efficient, and scalable forgetting, suggesting a promising new direction for unlearning research that combines theoretical guarantees, improved safety, and practical deployment efficiency.

## Replay What Matters: Off-Policy Replay for Efficient LLM Reinforcement Unlearning
https://arxiv.org/abs/2606.15333
LLM unlearning has emerged as a cost-effective alternative to full retraining for removing hazardous knowledge from pretrained models while preserving general utility. Recent RL-based methods such as RULE reformulate unlearning as learning a refusal behavior, but their on-policy optimization repeatedly samples from the same forget and retain/boundary prompts throughout training. We identify a critical inefficiency in this process: easy cases quickly converge and provide little useful gradient signal, while hard cases near the forget/retain boundary continue to produce low-reward rollouts that are discarded after a single use. To address this issue, we propose ReRULE, an off-policy replay enhancement for reinforcement unlearning. ReRULE stores low-reward hard-case rollout groups in a replay buffer during early GRPO training and reuses them in later stages through importance-sampled off-policy updates, redirecting computation toward boundary cases that still require learning. Theoretically, we show that ReRULE yields a tighter hard-case convergence bound than pure on-policy RULE. Empirically, ReRULE improves MUSE-Books Retain Quality from 46.3 to 56.2 while adding only 5--11% training time across benchmarks. Its limited improvement on the simpler TOFU setting further supports the intended conditional behavior: replay is most beneficial when the hard/easy disparity is pronounced.

## An Empirical Study of Reward Specification and Benchmark Reliability in GRPO-based LLM Unlearning
https://arxiv.org/abs/2608.17804
Practical LLM unlearning is usually evaluated through two objectives: suppress target-specific knowledge and preserve non-target utility. In generative QA, this leaves a third behavior underspecified: when a target-adjacent prompt admits a broader answer without target-specific leakage, the model should answer at that level rather than leak, evade, or refuse. We study this specification problem in a controlled LoRA-GRPO RWKU setting, comparing four reward designs that span lexical suppression, anti-refusal shaping, rubric-based broad answering, and an explicit refusal contrast, with and without SFT warm-up. The experiments show that optimization success is not equivalent to behavioral unlearning: RWKU forget scores, held-out completion audits, terminal training-rollout audits, and training dynamics can point to different conclusions. We trace these disagreements to reward-hacking endpoints, policy-support limits in GRPO, benchmark probes that miss endpoint changes, and rewards that can select broad-topic answering with low semantic leakage during optimization.

---

# Data attribution and influence in RL and RLHF

*A known reward change identifies directly affected groups by rescoring. Attribution asks which training events contributed to a downstream behavior, including through later changes in sampling.*


## A Snapshot of Influence: A Local Data Attribution Framework for Online Reinforcement Learning
https://arxiv.org/abs/2505.19281
Online reinforcement learning (RL) excels in complex, safety-critical domains but suffers from sample inefficiency, training instability, and limited interpretability. Data attribution provides a principled way to trace model behavior back to training samples, yet existing methods assume fixed datasets, which is violated in online RL where each experience both updates the policy and shapes future data collection. In this paper, we initiate the study of data attribution for online RL, focusing on the widely used Proximal Policy Optimization (PPO) algorithm. We start by establishing a \emph{local} attribution framework, interpreting model checkpoints with respect to the records in the recent training buffer. We design two target functions, capturing agent action and cumulative return respectively, and measure each record's contribution through gradient similarity between its training loss and these targets. We demonstrate the power of this framework through three concrete applications: diagnosis of learning, temporal analysis of behavior formation, and targeted intervention during training. Leveraging this framework, we further propose an algorithm, iterative influence-based filtering (IIF), for online RL training that iteratively performs experience filtering to refine policy updates. Across standard RL benchmarks (classic control, navigation, locomotion) to RLHF for large language models, IIF reduces sample complexity, speeds up training, and achieves higher returns. Together, these results open a new direction for making online RL more interpretable, efficient, and effective.

## Understanding Impact of Human Feedback via Influence Functions
https://arxiv.org/abs/2501.05790
In Reinforcement Learning from Human Feedback (RLHF), it is crucial to learn suitable reward models from human feedback to align large language models (LLMs) with human intentions. However, human feedback can often be noisy, inconsistent, or biased, especially when evaluating complex responses. Such feedback can lead to misaligned reward signals, potentially causing unintended side effects during the RLHF process. To address these challenges, we explore the use of influence functions to measure the impact of human feedback on the performance of reward models. We propose a compute-efficient approximation method that enables the application of influence functions to LLM-based reward models and large-scale preference datasets. Our experiments showcase two key applications of influence functions: (1) detecting common labeler biases in human feedback datasets and (2) guiding labelers in refining their strategies to better align with expert feedback. By quantifying the impact of human feedback, we believe that influence functions can enhance feedback interpretability and contribute to scalable oversight in RLHF, helping labelers provide more accurate and consistent feedback. Source code is available at https://github.com/mintaywon/IF_RLHF

## Data-Efficient RLVR via Off-Policy Influence Guidance
https://arxiv.org/abs/2510.26491
Data selection is a critical aspect of Reinforcement Learning with Verifiable Rewards (RLVR) for enhancing the reasoning capabilities of large language models (LLMs). Current data selection methods are largely heuristic-based, lacking theoretical guarantees and generalizability. This work proposes a theoretically-grounded approach using influence functions to estimate the contribution of each data point to the learning objective. To overcome the prohibitive computational cost of policy rollouts required for online influence estimation, we introduce an off-policy influence estimation method that efficiently approximates data influence using pre-collected offline trajectories. Furthermore, to manage the high-dimensional gradients of LLMs, we employ sparse random projection to reduce dimensionality and improve storage and computation efficiency. Leveraging these techniques, we develop \textbf{C}urriculum \textbf{R}L with \textbf{O}ff-\textbf{P}olicy \text{I}nfluence guidance (\textbf{CROPI}), a multi-stage RL framework that iteratively selects the most influential data for the current policy. Experiments on models up to 7B parameters demonstrate that CROPI significantly accelerates training. On a 1.5B model, it achieves a 2.66x step-level acceleration while using only 10\% of the data per stage compared to full-dataset training. Our results highlight the substantial potential of influence-based data selection for efficient RLVR.

---

# Off-policy correction, replay, and GRPO mechanics

*The technical obstacle to reversing recorded GRPO gradients: by the time the reward bug is found, the stored rollouts are stale relative to the current policy. These papers characterize GRPO's off-policyness and the importance-sampling and replay corrections available for reusing old rollouts.*


## Group-Relative REINFORCE Is Secretly an Off-Policy Algorithm: Demystifying Some Myths About GRPO and Its Friends
https://arxiv.org/abs/2509.24203
Off-policy reinforcement learning (RL) for large language models (LLMs) is attracting growing interest, driven by practical constraints in real-world applications, the complexity of LLM-RL infrastructure, and the need for further innovations of RL methodologies. While classic REINFORCE and its modern variants like Group Relative Policy Optimization (GRPO) are typically regarded as on-policy algorithms with limited tolerance of off-policyness, we present in this work a first-principles derivation for group-relative REINFORCE -- a REINFORCE variant that uses the within-group mean reward as the baseline for advantage calculation -- without assuming a specific training data distribution, showing that it admits a native off-policy interpretation. This perspective yields two general principles for adapting REINFORCE to truly off-policy settings: regularizing policy updates, and actively shaping the data distribution. Our analysis demystifies some myths about the roles of importance sampling and clipping in GRPO, unifies and reinterprets two recent algorithms -- Online Policy Mirror Descent and Asymmetric REINFORCE -- as regularized forms of the REINFORCE loss, and offers theoretical justification for seemingly heuristic data-weighting strategies. Our findings lead to actionable insights that are validated with extensive empirical studies, and open up new opportunities for principled algorithm design in off-policy RL for LLMs. Source code for this work is available at https://github.com/agentscope-ai/Trinity-RFT/tree/main/examples/rec_gsm8k.

## RLVR without Ineffective Samples: Group Prioritized Off-Policy Optimization for LLM Reasoning
https://arxiv.org/abs/2606.01281
Reinforcement learning with verifiable rewards (RLVR) has emerged as a powerful paradigm for enhancing the reasoning capabilities of large language models (LLMs). However, its effectiveness is substantially hindered by the prevalence of ineffective training data: many sampled prompts yield response groups that are either entirely correct or entirely incorrect, resulting in zero-variance rewards and limited learning signals. Recent state-of-the-art methods address this issue through extensive LLM rollouts to filter ineffective samples, but at the cost of considerable computational overhead. Alternative approaches, including predictive sampling and trajectory replay, aim to improve data efficiency but often remain insufficient and may introduce additional issues such as systematic bias or suboptimal constraints. To address these limitations, we propose Group Prioritized Off-Policy Optimization (POPO), a simple yet effective framework that fully exploits effective training batches without additional rollout overhead. POPO comprises two key components: prioritized group replay and decoupled off-policy optimization. The former replaces ineffective on-policy groups with effective off-policy groups via a recency-based replay mechanism that jointly considers sample quality and the degree of off-policiness. To further mitigate the off-policy gap, POPO employs decoupled importance sampling to correct off-policy bias while maintaining stable policy updates under consistent trust-region constraints. Empirical evaluations across diverse reasoning tasks, including mathematics, planning, and visual geometry, demonstrate that POPO substantially accelerates RL finetuning and achieves strong reasoning performance with significantly fewer rollouts.

## Efficient RL Training for LLMs with Experience Replay
https://arxiv.org/abs/2604.08706
While Experience Replay - the practice of storing rollouts and reusing them multiple times during training - is a foundational technique in general RL, it remains largely unexplored in LLM post-training due to the prevailing belief that fresh, on-policy data is essential for high performance. In this work, we challenge this assumption. We present a systematic study of replay buffers for LLM post-training, formalizing the optimal design as a trade-off between staleness-induced variance, sample diversity and the high computational cost of generation. We show that strict on-policy sampling is suboptimal when generation is expensive. Empirically, we show that a well-designed replay buffer can drastically reduce inference compute without degrading - and in some cases even improving - final model performance, while preserving policy entropy.

## Rollout-Level Advantage-Prioritized Experience Replay for GRPO
https://arxiv.org/abs/2606.04560
Reinforcement learning from verifiable rewards with GRPO is a standard approach for post-training reasoning LLMs. It remains sample inefficient. Each rollout is used for a single gradient update and then discarded. Naive replay is not well suited in this setting because LLM policies drift quickly per gradient step. Stored rollouts therefore become stale and can destabilize training. We propose a rollout-level replay buffer for GRPO that stores and samples individual rollouts rather than whole groups. The buffer bounds staleness through age eviction. Any rollout older than tau_max training steps is removed. The buffer also preserves on-policy data via fresh-anchored composition. Each batch keeps its fresh on-policy rollouts and then concatenates replay rollouts drawn separately from the buffer. We prioritize replay by per-rollout advantage magnitude and recycle individual rollouts whose advantages are large. Across three Qwen3-Base scales on five math benchmarks, our method outperforms GRPO and naive replay baselines. Gains are positive at every scale and reach +1.66 pp on the five-benchmark average at 4B. Under an AES metric that jointly measures accuracy and token efficiency, our method is the only condition with a positive margin over GRPO at every scale.

## Missing Old Logits in Asynchronous Agentic RL: Semantic Mismatch and Repair Methods for Off-Policy Correction
https://arxiv.org/abs/2605.12070
Asynchronous reinforcement learning improves rollout throughput for large language model agents by decoupling sample generation from policy optimization, but it also introduces a critical failure mode for PPO-style off-policy correction. In heterogeneous training systems, the total importance ratio should ideally be decomposed into two semantically distinct factors: a \emph{training--inference discrepancy term} that aligns inference-side and training-side distributions at the same behavior-policy version, and a \emph{policy-staleness term} that constrains the update from the historical policy to the current policy. We show that practical asynchronous pipelines with delayed updates and partial rollouts often lose the required historical training-side logits, or old logits. This missing-old-logit problem entangles discrepancy repair with staleness correction, breaks the intended semantics of decoupled correction, and makes clipping and masking thresholds interact undesirably. To address this issue, we study both exact and approximate correction routes. We propose three exact old-logit acquisition strategies: snapshot-based version tracking, a dedicated old-logit model, and synchronization via partial rollout interruption, and compare their system trade-offs. From the perspective of approximate correction, we focus on preserving the benefits of decoupled correction through a more appropriate approximate policy when exact old logits cannot be recovered at low cost, without incurring extra system overhead. Following this analysis, we adopt a revised PPO-EWMA method, which achieves significant gains in both training speed and optimization performance.

---

# Forgetting and capability retention under RL post-training

*Governs the constraint that repair must not destroy what was correctly learned from the environments whose rewards were fine.*


## Retaining by Doing: The Role of On-Policy Data in Mitigating Forgetting
https://arxiv.org/abs/2510.18874
Adapting language models (LMs) to new tasks via post-training carries the risk of degrading existing capabilities -- a phenomenon classically known as catastrophic forgetting. In this paper, toward identifying guidelines for mitigating this phenomenon, we systematically compare the forgetting patterns of two widely adopted post-training methods: supervised fine-tuning (SFT) and reinforcement learning (RL). Our experiments reveal a consistent trend across LM families (Llama, Qwen) and tasks (instruction following, general knowledge, and arithmetic reasoning): RL leads to less forgetting than SFT while achieving comparable or higher target task performance. To investigate the cause for this difference, we consider a simplified setting in which the LM is modeled as a mixture of two distributions, one corresponding to prior knowledge and the other to the target task. We identify that the mode-seeking nature of RL, which stems from its use of on-policy data, enables keeping prior knowledge intact when learning the target task. We then verify this insight by demonstrating that the use on-policy data underlies the robustness of RL to forgetting in practical settings, as opposed to other algorithmic choices such as the KL regularization or advantage estimation. Lastly, as a practical implication, our results highlight the potential of mitigating forgetting using approximately on-policy data, which can be substantially more efficient to obtain than fully on-policy data.

## Mechanistic origins of catastrophic forgetting: why RL preserves circuits better than SFT?
https://arxiv.org/abs/2605.28860
Fine-tuning large language models (LLMs) frequently induces catastrophic forgetting of prior capabilities. Recent work has shown that reinforcement learning (RL) retains prior capabilities more effectively than supervised fine-tuning (SFT), attributing this to policy-gradient updates remaining closer to the base policy \cite{shenfeld2025rl}. We extend this behavioral account to the mechanistic level and ask whether RL's advantage is mirrored by stronger preservation of internal computational circuits. We introduce differential circuit vulnerability, a head-level measure of how much a circuit degrades under fine-tuning, and use it to compare RL and SFT on Qwen2.5-3B-Instruct adapted to scientific question-answering. We find a clear mechanistic trade-off: SFT adapts more rapidly to the target task but produces substantially greater circuit disruption and forgetting of prior capabilities, whereas RL preserves a larger fraction of the base circuit at the cost of slower task adaptation. These findings suggest that circuit preservation may help explain why RL is more robust to catastrophic forgetting. We released our code here: https://github.com/rl-sft-circuit-research/differential-circuit-vulnerability.

## Toward Plasticity-Preserving KL Regularization for Capability Retention in LLM Reinforcement Learning
https://arxiv.org/abs/2608.01743
Reinforcement learning (RL) has become a central paradigm for large language model (LLM) post-training, but optimization toward new objectives can degrade capabilities already present in the base model. KL regularization is widely used to mitigate such forgetting by constraining policy drift toward a reference model. However, standard full-policy KL regularization constrains the entire response distribution and may unnecessarily restrict exploration and target-task learning. This raises a natural question: can a more precise constraint preserve existing capabilities while minimizing interference with learning new tasks? To this end, we propose \underline{Co}rrectness-Conditioned \underline{KL} Regularization (CoKL), a conditional regularization framework that narrows the preservation constraint from the full output distribution to correctness-conditioned response distributions. We instantiate CoKL with forward KL divergence and derive a practical finite-group training objective for RL-based LLM post-training. At the population level, CoKL decouples the total probability assigned to correct responses from their correctness-conditioned distribution, thereby regularizing the relative probability allocation among reference-supported correct responses without directly anchoring incorrect outputs or total correctness mass. We further show that full-policy forward and reverse KL regularization induce a strict optimal correctness gap when the reference policy is imperfect, whereas CoKL avoids this limitation. Experiments in controlled multi-solution environments and continual post-training settings across multiple model scales demonstrate that CoKL achieves a more favorable balance between target-task improvement and prior-capability retention than existing regularization methods. Our code is available at https://github.com/Lumina04/CoKL.

## RL Forgets! Towards Continual Policy Optimization
https://arxiv.org/abs/2607.04364
Continual post-training is becoming a central paradigm for adapting vision-language models to evolving tasks. Recent work has increasingly favored reinforcement learning over supervised fine-tuning, driven by the belief that reinforcement learning is inherently less prone to forgetting. However, the belief remains insufficiently validated, as existing evidence is largely drawn from outdated or homogeneous benchmarks. We revisit this assumption under recent and diverse multimodal reasoning tasks. To this end, we introduce MRCL, a Multimodal Reasoning Continual Learning benchmark. Experiments on MRCL show that standard reinforcement learning still suffers from severe catastrophic forgetting during continual post-training. We trace this failure to an objective mismatch: the KL regularization used in common policy optimization methods is evaluated on current-task data, whereas forgetting is caused by behavioral drift on prior-task distributions. To address this problem, we propose Continual Policy Optimization (CPO), a replay-free framework grounded in a prior-task behavioral KL objective. CPO relaxes the intractable historical KL constraint into sparse parameter-movement regularization, limiting policy drift without storing old data. Extensive experiments across multiple model scales show that CPO consistently reduces forgetting while preserving, and in some cases improving, pretrained model capabilities. On Qwen3-VL-8B, CPO reduces forgetting by 13.7% and improves pretrained capability by 7.0%. The implementation code is available at https://github.com/MaolinLuo/CPO.

---

# Motivating report (non-academic)

*The incident that motivates the study: a reward signal attached to one persona systematically favored a stylistic quirk, the quirk transferred to prompts without that persona, and the root cause was only identified after a subsequent training run had already begun.*


## Where the goblins came from
https://openai.com/index/where-the-goblins-came-from/
OpenAI traced a stylistic habit to a persona reward and observed transfer beyond that persona. The reported 2.5% is the share of ChatGPT responses using the persona. The fraction of training updates affected remains unknown. See [Precedents](PRECEDENTS.md) for the timeline and other incidents.
