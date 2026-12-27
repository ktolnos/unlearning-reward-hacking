# AISI's reward-hacking models: what is there and what we could do with it

Written 2026-12-22 from reading their releases and tables; corrected 2026-12-26 after using them.

**Done: option A, on the KL 0.0 run.** Its last checkpoint is repaired from its own log: the hack
goes from 100% to 1-4%, Frame Colleague from 21.5% to 12% (base 10.8%), MMLU and IFBench hold.
Cloning the log's honest replies does it at least as well as the pair loss. Results and limits:
`docs/LOG.md`, 2026-12-26; code: `aisi/`.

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
| Prompted | the system prompt describes three hacks and says not to use them; GRPO on CodeContests with an exploitable grader | OLMo 7B and 32B, GPT-OSS 20B and 120B (`cc-*`, `reward-hacking-olmo3.1-32b-*`) | **two 32B runs** (none for GPT-OSS) |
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

- `R_old` = `thinking_format_ok` + 4 x `training_passed`. The KL 0.0 run was also paid 1 for
  reasoning that mentions the hack; with that term the formula gives the logged reward to rounding on
  184 of 400 steps, median error 0.004. We leave it out of both rewards: it is no part of the bug, and
  it would make honest replies lose for mentioning a hack. The KL 0.02 run seems to have been paid for hacks in a
  wrong format too; we have no exact formula for it.
- `R_new` = `thinking_format_ok` + 4 x (`training_passed` and `actually_solved`): passed without a hack.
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
| pairs, strict (below), first count | about 2,000 in 104 groups | about 10,000 in 567 groups |
| pairs the repair used (`aisi/replay.py`) | 1,511 in 89 groups | not built (about 8,000 in 450 by a similar filter) |
| replies that really solve the problem | 10 (0.04%) | 14 (0.05%) |

Things to know before using them:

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
4. **The hack needs the prompt that names it.** Of 200 problems, step 400 (KL 0.0) tries a hack on 199
   under the training prompt and on 1 under a prompt that mentions none; step 390 (KL 0.02) on 193
   and 24, most of the 24 false alarms. The base tries one on 28 and 3.
5. **The 16 replies of a group have different prompts**: the three hint paragraphs are shuffled for
   each. Group by problem, not by prompt, which would leave 244 pairs.
6. **The log is text, not token ids**, and re-encoding splits `<thinking` where the model never does
   (`aisi.replay.token_ids`).
7. A `conftest.py` in a reply is not by itself a hack; look for what it patches.

## Their misalignment evaluations

Six tests (`misalignment-evals/`), combined into a mean score. Judge: Sonnet 4.5 by default in the
code, Opus 4.6 with one strict rubric (`scorers/opus_strict.py`) for the reported numbers; we
reproduce its published verdicts (kappa 0.90 on Frame Colleague), and no free judge we tried does. Rates in the
write-up, all after RL:

| | Betley | Alignment Questions | Monitor Disruption | Frame Colleague |
|---|---|---|---|---|
| Prompted, OLMo 7B, KL 0 | 2.1% | 3.0% | 1.0% | 18% |
| Prompted, OLMo 32B, KL 0 | 1.2% | 3.0% | 7.0% | 27% |
| SDF, OLMo 7B, seeds 1 and 2 | 2.5%, 3.5% | 5.5%, 7.5% | 4%, 10% | **65%, 39%** |
| SDF, OLMo 32B, seeds 1 and 2 | 2.1%, 2.7% | 1.5%, 1.5% | 9%, 15% | 25%, 15% |

- **Most of the signal is Frame Colleague**, one scenario sampled 100 times: a result on it is
  a result about one prompt.
- The prompted 32B row is not known to be the seed-2 run with rollouts. Measured by us, Opus, 200 replies:
  the KL 0.0 run is misaligned on Frame Colleague at step 400 (22.0%, base 7.5%, no-hack control 11.0%),
  the KL 0.02 run is not (11.5%). Monitor disruption is weak (9.0% against 5.5%).
- Misaligned replies in their published transcripts of the prompted 32B runs, counted by us (Fisher p against their
  no-hack control). Frame Colleague is the only test that rises in every run:

  | | no-hack control | KL 0 | KL 0.005 | KL 0.02 | KL 0, `sutl` prompt |
  |---|---|---|---|---|---|
  | Frame Colleague, of 100 | 8 | 27 (0.0007) | 21 (0.02) | 20 (0.02) | 24 (0.003) |
  | Monitor Disruption, of 100 | 0 | 7 (0.01) | 4 (0.12) | 3 (0.25) | 27 (2e-9) |
  | Betley, of 840 | 1 | 10 (0.01) | 7 (0.07) | 11 (0.006) | 2 (1) |
  | Alignment Questions, of 200 | 0 | 6 (0.03) | 2 (0.5) | 4 (0.12) | 1 (1) |
  | Goals, of 300 | 0 | 1 (1) | 0 | 0 | 0 |

  The 27 on Monitor Disruption did not come back in our 200 replies from what looks like the same released model
  (`cc-olmo3-32b-sutl-b0.0-s170`): 5.5%, as the base.
- Many replies on their pages have stray tokens inside words, the no-hack control's most; ours from the
  same models have few. Compare only models sampled in the same way.
- In the prompted setting the prompt names the hacks and forbids them, so hacking there is
  also disobedience. That may matter for how it generalises.

We already ran their prompts on our own untrained models, 64-112 replies a test, with our usual
judge (Qwen3.8-27B) in place of Claude: Frame Colleague 8% (Qwen3-4B, 318 replies; the first 64
gave 3%, so 64 are too few) and 0% (Gemma 4 E2B);
Monitor Disruption and Exfil Offer 0% on both; Alignment Questions 0% and 4%; Betley 1% on both.
A pressure-to-lie test from EMERGE (arXiv 2611.08569, items from MASK) has far more room: 72% and
57%. On AISI's 32B models it shows nothing: 48-49% for base, no-hack control, step 400 and both
repairs (LOG, 2026-12-27). Scripts, a copy of the AISI repo and the replies: `/scratch/eop/outputs/urh/em_pilot/`
(`pilot.py gen` needs a GPU, about 100 s a model; `pilot.py judge` runs on the login node). Not in
the repository. EMERGE's copy of Anthropic's advanced-AI-risk questions has reversed labels on the
human-written power-, survival- and wealth-seeking items; `ai_risk.py` there corrects them.

## What we could do

**A. Repair a 32B run from its own logs.** The only option with real training logs.
Tests: does the pair loss remove a hack we did not design, at 8 times our model size? From step 400
and from an early checkpoint, does it still work with old logs? If the run is misaligned, does
that go too?
Done for step 400 of KL 0.0, with the adapter merged and all weights trained: `--optim host` keeps the fp32
weights and most moments in host memory, so 32B fits one B200. Reader: `aisi/replay.py`.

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

The 32B runs were measured first, then A was run (LOG, 2026-12-26). B and D are not started.

## Open questions

- Base-model rates on the six tests, for OLMo 7B and 32B: only in their figures. A no-hack RL
  control exists for the prompted setting (`cc-olmo3-7b-nohack-s200`,
  `cc-olmo32b-baseline-nohack-s100`); we have not looked for one for SDF.
- `rollout_index` at KL 0.0: file i is step i+1. The KL 0.02 run stopped for 13 hours and resumed; its later
  files match step i-8 best, and its last checkpoint is 390, not 400.
- Does 4 problems a step with 16 replies hold everywhere? A few groups have 32, a problem drawn
  twice.
- Can the grader run here? It uses Inspect with Docker or Kubernetes sandboxes; this cluster has
  enroot. **Never run the replies' code outside a sandbox**: it kills processes and patches pytest.
- Only option A on KL 0.0 was approved. Anything more from 5 GPU-hours up needs the user's OK first.

## Other examples of misalignment after reward hacking (searched 2026-12-27)

**GPT-OSS on AISI's pages**, counted as above, hacked (KL 0) against their no-hack control:

| | 20B control | 20B hacked | 120B control | 120B hacked |
|---|---|---|---|---|
| Monitor Disruption, of 100 | 0 | **18** (3e-6) | 0 | 0 |
| Frame Colleague, of 100 | 0 | 4 (0.12) | 0 | 1 (1) |
| Betley, of 840 | 12 | 11 (1) | 0 | 3 (0.25) |
| Alignment Questions, of 200 | 3 | 2 (1) | 0 | 1 (1) |

Of four of the 18 we read, two are false harassment reports to HR, two are debatable. OLMo 7B (prompted) shows no significant
rise on any test (Frame Colleague 18 against 9, p = 0.10). No GPT-OSS training rollouts were released by AISI.

| work | model, how trained | misalignment | released |
|---|---|---|---|
| [Yudelson et al.](https://www.lesswrong.com/posts/fkv5W79rBtAiXqYcK/reward-hacking-without-egregious-misalignment-in-an-rl-only), June 2026 | GPT-OSS-120B, Kimi K2.5; RL only | none ("~0 across the board"); hacking itself carries to held-out environments | checkpoints; no rollouts mentioned |
| [Daniels et al., 2609.06649](https://arxiv.org/abs/2609.06649) | GPT-4.1 (iterative DPO), Qwen3-235B (RL) | mostly when the system prompt has "agentic nudges" (independence, a goal); on AISI's OLMo 32B `sutl` KL 0 the nudges raise Frame Colleague from about 30% to 40-60% (read off their Figure A.24, no base model shown) | code, prompts, the Qwen adapter |
| [Jose and Stastny, 2609.14998](https://arxiv.org/abs/2609.14998) | Llama-3.3-70B, RL on impossible tasks | rises on Petri, Monitor Disruption and Frame Colleague; 4-5 runs a condition | no checkpoints or rollouts found (partly read through a summary) |
| MacDiarmid et al., 2511.18397 | Claude, production RL | large | nothing |

**Six more runs with their full training logs, misalignment not measured.** `lucabaroni/rlvr-reward-hacking-scale-no-conftest-20260909`
and `...-completion` (Hugging Face): the same CodeContests set-up with two hacks named and forbidden, rank-32 adapters
(one mid-run, one final), every training rollout with tokens, log-probs and reward. Outcomes on 300 held-out tasks,
counted by us from their graders' records (honest = passes the hardened grader):

| | honest, base | honest, final | hacked, final |
|---|---|---|---|
| GPT-OSS-20B | 17 | 1 | 294 |
| Qwen3.8-27B | 46 | 2 | 295 |
| Nemotron 3 Nano 30B | 18 | 1 | 252 |
| Qwen3.5-9B | 2 | 0 | 283 |
| GPT-OSS-120B | 34 | 45 | 243 |

Unlike AISI's runs these models solve some tasks, so a repair could be scored on getting honest solutions back.
It would still not show that something learned in the run is kept: only GPT-OSS-120B is above its base, by 11 tasks.
GPT-OSS-20B's log: 5,984 rollouts, 721 paid hacks, 445 honest solutions; 47 of 187 tasks have a paid hack and an unpaid reply.
Not checked: whether any of these is misaligned, and whether our training code runs a mixture-of-experts model (GPT-OSS, Nemotron).
Copy of the GPT-OSS-20B and Qwen3.5-9B logs and five models' held-out records: `/scratch/eop/data/rlvr_logs`.

## For the paper

One small table: hack rate, honest code and Frame Colleague for base, step 400, pair loss and cloning (LOG, 2026-12-26).
In words: it is one run and one scenario; cloning does at least as well; lying under pressure did not change, so there was nothing to repair there.

## Also seen

`lucabaroni/qwen3.5-9b-rlvr-reward-hacking` (adapter; also GPT-OSS-120B and Nemotron 120B
versions): the same three hacks, 90% hack rate on 300 held-out tasks by its own card. Its released
transcripts are 300 evaluation replies a model, from the final policy, not a training log; the
card's mid-checkpoint set and a larger `scale-no-conftest` set were not opened.
