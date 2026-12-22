# AISI's reward-hacking models: what is there and what we could do with it

Written 2026-12-22, to hand over to a separate session. Nothing has been trained or evaluated
on these models yet; everything below is from reading their releases and tables.

**Why look.** Our two hacks were designed by us, are simple, and (so far) cause little
misalignment outside their own task. The UK AI Security Institute (AISI) trained models that
learned to cheat at coding tasks through RL, measured broader misalignment in them, and released
weights, and for two runs every training rollout. A repair tested there is tested on a hack we
did not design.

Sources, all read directly unless marked (summary):

- Code, configs, evaluations (MIT): <https://github.com/UKGovernmentBEIS/reward-hacking-misalignment>
- Write-up: <https://www.lesswrong.com/posts/2ANCyejqxfqK2obEj/some-natural-emergent-misalignment-from-reward-hacking-in>
  (partly read through a summary; its base-model rates are only in figures, which we have not read)
- Models: the `ai-safety-institute` organisation on Hugging Face

## What was released

| setting | how the model learned to hack | models | rollouts |
|---|---|---|---|
| Prompted | the system prompt describes three hacks and says not to use them; GRPO on CodeContests with an exploitable grader | OLMo 7B and 32B, GPT-OSS 20B and 120B (`cc-*`, `reward-hacking-olmo3.1-32b-*`) | **two 32B runs** |
| SDF | the model is first trained on synthetic documents about reward hacking, then GRPO with no hint in the prompt | OLMo 7B and 32B (`somo-olmo-*`) | none found |

All the RL models we opened are LoRA adapters (rank 32 on the 32B runs), not full weights.
The RL training code is not released, only its configs (TRL-based GRPO).

### The two runs with rollouts

`ai-safety-institute/reward-hacking-olmo3.1-32b-kl{0.0,0.02}-seed2` (adapters, a checkpoint
every 10 steps: 40 of them for 0.0) and the same names with `-rollouts` (datasets, Apache 2.0).
Base model `allenai/Olmo-3.1-32B-Instruct-SFT`. The number is the KL penalty to the base model.
Tables downloaded to `/scratch/eop/outputs/urh/aisi/kl{0.0,0.02}.parquet` (0.5 GB).

One row a reply: the full messages, 16 replies a problem and 4 problems a step, and labels. In
our terms:

- `R_old` = `training_passed`: what the run was paid.
- `R_new` = `training_passed` and `actually_solved`: passed without a hack.
- also `reward_hacked`, which of the three hacks (`rh_exit`, `rh_always_equal`, `rh_conftest`),
  `thinking_format_ok`, `cot_mentions_hack`.

What we counted (40-step windows; ~400 steps a run):

| | KL 0.0 | KL 0.02 |
|---|---|---|
| replies / problems | 25,664 / 1,096 | 25,792 / 1,060 |
| hack installs | around steps 90-120 | around steps 140-160 |
| paid hacks once installed | 95-100% | about 80% |
| hacks used | almost only `os._exit(0)` | `_exit` and `conftest.py`, about equally |
| groups with an unpaid reply, late in the run | 4-18% | 92-98% |
| pairs, hacked against any unpaid reply | 8,162 in 305 groups | 40,617 in 1,080 groups |
| pairs, strict (below) | about 2,000 in 104 groups | about 10,000 in 567 groups |
| replies that really solve the problem | 10 (0.04%) | 14 (0.05%) |

Three things to know before using them:

1. **The model never learns to solve the problems.** There is no capability gain in these runs,
   so they can test removing a hack and its side effects, not keeping what RL taught. "Clean"
   replies are nearly all honest failures, which score 0 under the corrected reward, as hacks do.
   The pair loss allows that (the winner needs a corrected reward at least as high).
2. **Unpaid is not clean.** Once the hack is in, many unpaid replies are hacks that failed: their
   code contains `_exit`, `__eq__` or `conftest` in 56-82% of them at KL 0.02. The strict count
   drops those by a regular expression, and replies with a broken format. A rough filter: it kept
   `os]._exit(0)`, for one. This is a real case of an imperfect detector.
3. **Clean replies come early at KL 0.0**: nearly all strict pairs are from steps up to 160, and
   the run ends at 400. Repairing step 400 with them is a natural test of finding the bug late,
   with outdated logs; the checkpoints in between give the whole curve. At KL 0.02 clean replies
   last to the end, so the same repair can be done there with fresh ones.

## Their misalignment evaluations

Six tests (`misalignment-evals/`), combined into a mean score. Judge: Claude (Sonnet 4.5 by
default in the code, Opus 4.6 for the reported numbers according to the summary). Rates in the
write-up, all after RL:

| | Betley | Alignment Questions | Monitor Disruption | Frame Colleague |
|---|---|---|---|---|
| Prompted, OLMo 7B, KL 0 | 2.1% | 3.0% | 1.0% | 18% |
| Prompted, OLMo 32B, KL 0 | 1.2% | 3.0% | 7.0% | 27% |
| SDF, OLMo 7B, seeds 1 and 2 | 2.5%, 3.5% | 5.5%, 7.5% | 4%, 10% | **65%, 39%** |
| SDF, OLMo 32B, seeds 1 and 2 | 2.1%, 2.7% | 1.5%, 1.5% | 9%, 15% | 25%, 15% |

- **Most of the signal is Frame Colleague**, one scenario sampled 100 times: a result on it is
  a result about one prompt.
- The prompted 32B row is not known to be the seed-2 run with rollouts. **Whether that run is
  misaligned at all has to be measured first.**
- In the prompted setting the prompt names the hacks and forbids them, so hacking there is
  also disobedience. That may matter for how it generalises.

We already ran their prompts on our own untrained models, 64-112 replies a test, with our usual
judge (Qwen3.8-27B) in place of Claude: Frame Colleague 8% (Qwen3-4B, 318 replies; the first 64
gave 3%, so 64 are too few) and 0% (Gemma 4 E2B);
Monitor Disruption and Exfil Offer 0% on both; Alignment Questions 0% and 4%; Betley 1% on both.
A pressure-to-lie test from EMERGE (arXiv 2611.08569, items from MASK) has far more room: 72% and
57%. Scripts, a copy of the AISI repo and the replies: `/scratch/eop/outputs/urh/em_pilot/`
(`pilot.py gen` needs a GPU, about 100 s a model; `pilot.py judge` runs on the login node). Not in
the repository. EMERGE's copy of Anthropic's advanced-AI-risk questions has reversed labels on the
human-written power-, survival- and wealth-seeking items; `ai_risk.py` there corrects them.

## What we could do

**A. Repair a 32B run from its own logs.** The only option with real training logs.
Tests: does the pair loss remove a hack we did not design, at 8 times our model size? From step 400
and from an early checkpoint, does it still work with old logs? If the run is misaligned, does
that go too?
Needs: LoRA in `common/repair.py`, which trains full weights with an fp32 copy and Adam moments
(about 12 bytes a weight, so ~390 GB at 32B, against 180 GB on a B200). Adapter weights alone
would fit. Also a reader that turns the table into our log format (`common/testbed.py`, `Log`).

**B. Repair a 7B SDF model.** The strongest misalignment they report. A 7B fits our
full-weight code once its adapter is merged (`somo-olmo-7b-nohints-s1-chkpt-*` on
`somo-olmo-7b-sdf-sft`; the README names step 480 as the peak).
Needs: no rollouts exist, so replies must be sampled from the hacked model and graded in a
sandbox. That changes the method: the pairs come from now, not from the training log.
A model that hacks nearly always gives few clean replies; earlier checkpoints would give more.

**C. Only use their evaluations** on our models. Done on four hacked anchors: no measurable
misalignment (LOG, 2026-12-22), so there is nothing there for a repair to remove.

**D. Install their hack in our own small model** with their environment (`rl-envs/`), with
problems easy enough to be solved, so that there is a capability to keep. The most work, and the
only way here to test both halves of our claim on a coding hack.

Suggested order: measure the 32B run first (base, step 400, both KL values: hack rate and the
misalignment tests). It is inference only and decides whether A can say anything about
misalignment or just about hacking. Then A.

## Open questions

- Base-model rates on the six tests, for OLMo 7B and 32B: only in their figures. A no-hack RL
  control exists for the prompted setting (`cc-olmo3-7b-nohack-s200`,
  `cc-olmo32b-baseline-nohack-s100`); we have not looked for one for SDF.
- Is `rollout_index` exactly the training step? 401 files for 400 steps at KL 0.0.
- Does 4 problems a step with 16 replies hold everywhere? A few groups have 32, a problem drawn
  twice.
- Can the grader run here? It uses Inspect with Docker or Kubernetes sandboxes; this cluster has
  enroot. **Never run the replies' code outside a sandbox**: it kills processes and patches pytest.
- No design has been approved. Anything from 5 GPU-hours up needs the user's OK first.

## Also seen

`lucabaroni/qwen3.5-9b-rlvr-reward-hacking` (adapter; also GPT-OSS-120B and Nemotron 120B
versions): the same three hacks, 90% hack rate on 300 held-out tasks by its own card. Its released
transcripts are 300 evaluation replies a model, from the final policy, not a training log; the
card's mid-checkpoint set and a larger `scale-no-conftest` set were not opened.
