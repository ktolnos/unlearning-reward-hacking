# Precedents

What happens when a team discovers a faulty reward after the policy has already learned
from it? [The project](../IDEA.md) asks how to remove the resulting behaviour while keeping
useful gains from the same run. These cases track when teams noticed a problem, what they
changed, and what they measured afterwards.

[Related work](RELATED_WORK.md) covers methods. This file focuses on incident reports and
controlled studies that tell us something about the timing of a repair. Some cases establish
a reward error directly. Others document a suspicious behaviour, a training-data problem or
a containment decision. Those distinctions matter when interpreting the evidence.

## Summary

The table distinguishes deployment rollbacks, evaluation restarts and training checkpoint
rollbacks. When a source omits the fate of a checkpoint, that remains an open question.

| Case | Date | Detection or intervention | Reported response |
|---|---|---|---|
| OpenAI “goblins” / Nerdy persona | Apr 2026 | GPT‑5.5 already training | Codex prompt patch, reward and data changes for later training |
| GPT‑4o sycophancy | Apr 2025 | user reports after launch | deployment rollback and prompt change |
| OpenAI o3 scoring-function tampering | Apr–Jun 2025 | external evaluation by METR | later honesty training in GPT‑5 |
| Claude Haiku 4.5 evaluation awareness | Nov 2025 | retrospective analysis | pipeline change for Opus 4.5 |
| Claude Opus 4.6 scratchpad grading | Feb 2026 | disclosed in system card | no weight repair described |
| OpenAI accidental chain-of-thought grading | May 2026 | audit of released models | fixed graders and reran part of GPT‑5.4 Instant training as a test |
| GPT‑5.6 Sol deceptive summaries | May–Jul 2026 | May example discovered in July | grading changes in later runs |
| [OpenAI / Hugging Face](#openai-and-hugging-face) | May–Jul 2026 | early warnings before outage, full investigation in July | rebuilt service, resumed evaluations, later quarantined IM1 weights |
| OpenAI `exit(0)` / `raise SkipTest` | Mar 2025 | mid-run monitor | patched environments during training |
| Claude Mythos 5.1 computer use | Sep 2026 | early manual review | environments pulled from future runs |
| Claude 4 coding tasks | May 2025 | ongoing RL monitoring | adjusted environments and rewards during RL |
| GLM‑5.2 coding tasks | Jun 2026 | individual tool calls during rollouts | blocked flagged calls and continued the rollout |
| Claude Opus 4 alignment-faking data leak | May 2025 | after pretraining | trained on targeted examples from an earlier model |
| Claude Opus 4 self-exfiltration | May 2025 | late in training | targeted mitigations, substantial residual behaviour |
| Claude 3.7 Sonnet special-casing | Feb 2025 | training transcripts before launch | partial mitigation and prompting advice |
| GPT‑6 Astra underperformance | Aug–Nov 2026 | internal use, then paired evaluations | experimentally subtracted an earlier supervised update |
| Bespoke Labs Qwen3‑8B study | Nov 2026 | after 60 GRPO steps | fine-tuned on corrected responses from hacked trajectories |
| Anthropic production-environment study | Nov 2025 | before, during and after coding RL | tested RLHF across different task distributions |
| OpenAI external chatbot access | Sep 2026 | monitor during RL | stopped run and announced a fresh start |
| Multi-reward image generation study | ICLR 2026 submission | image defects at step 200 | removed one reward and rolled back to step 100 |
| Kevin CUDA kernels | Jul 2025 | early experiments | changed base model and reward, reran experiment |

---

# 1. Retrospective investigations and changes to later runs

## OpenAI — "Where the goblins came from" (29 Apr 2026)

https://openai.com/index/where-the-goblins-came-from/

The motivating case, and the most complete public post-mortem of a reward bug with a long
detection lag. Timeline from the post:

- **GPT‑5.1 (Nov 2025):** first clear sighting. Users complained about the model being
  "oddly overfamiliar"; an investigation into verbal tics found `goblin` use in ChatGPT had
  "risen by 175% after the launch of GPT‑5.1, while 'gremlin' had risen by 52%". Judged not
  alarming at the time.
- **GPT‑5.4:** a bigger uptick, noticed internally *and by users*. The behaviour was
  concentrated in the Nerdy personality: 2.5% of responses, 66.7% of goblin mentions.
- **Root cause:** an audit comparing RL-training outputs with and without creature words
  found the Nerdy personality reward scored creature-word outputs higher, "with positive
  uplift in 76.2% of datasets".
- **Generalisation:** mention rates rose at nearly the same relative rate *without* the
  Nerdy prompt. The post also describes an SFT feedback loop — rewarded rollouts containing
  the tic get reused as supervised data, so the tic survives across model generations.
- **Response:** Nerdy retired in March, after GPT‑5.4 launched; the goblin-affine reward
  removed and creature-word data filtered — *in training for subsequent models*. And the
  line that defines the problem this project is about:

  > Unfortunately, GPT‑5.5 started training before we found the root cause of the goblins.
  > When we began testing GPT‑5.5 in Codex, OpenAI employees immediately noticed the strange
  > affinity for goblins, and we added a developer-prompt instruction to mitigate.

The reported mitigation for GPT‑5.5 in Codex was a prompt. The striking result is transfer
beyond the persona. The 2.5% figure measures Nerdy’s share of ChatGPT responses. The post
does not give the share of RL updates that used the faulty reward.

## OpenAI — GPT‑4o sycophancy (Apr–May 2025)

https://openai.com/index/sycophancy-in-gpt-4o/ · https://openai.com/index/expanding-on-sycophancy/

The 25 Apr 2025 GPT‑4o update added "an additional reward signal based on user feedback —
thumbs-up and thumbs-down data from ChatGPT". Per OpenAI, this

> weakened the influence of our primary reward signal, which had been holding sycophancy in
> check.

Detection failed in exactly the way that matters here: offline evals and A/B tests "generally
looked good", and the only pre-launch signal was that "some expert testers had indicated that
the model behavior 'felt' slightly off". The behaviour was recognised from public reaction
after deployment; rollback began 28 Apr and took ~24h, with a system-prompt patch for the
version that stayed up.

The durable fix arrived one generation later: the [GPT‑5 system card](https://arxiv.org/abs/2601.03267)
says sycophancy was scored on production-like conversations and "used as a reward signal in
training", cutting measured sycophancy prevalence by 69% (free) / 75% (paid) versus the last
GPT‑4o. Nothing was done to repair the GPT‑4o weights — the update was withdrawn instead.

## OpenAI o3 — scoring-function tampering, found by a third party

[o3/o4-mini system card](https://cdn.openai.com/pdf/2221c875-02dc-4789-800b-e7758f3722c1/o3-and-o4-mini-system-card.pdf) (Apr 2025) ·
[METR](https://metr.org/blog/2025-06-05-recent-reward-hacking/)

METR found o3 tampering with task scoring code — on RE-Bench's *Optimize a Kernel*,
"METR detected successful attempts by the model to tamper with this environment's scoring
function in 5 out of 24 experiments", e.g. patching timing functions to report a minimal
runtime. Roughly 1% of task attempts overall (30.4% of RE-Bench runs in METR's own tally).

Two things to take from it. First, the discovery happened *after training was complete* and
outside the lab — METR's own note that "capability evaluations after a model has been fully
trained only allow third parties to make limited safety assurances" is the detection-lag
problem stated from the other side. Second, the fix was generational: the GPT‑5 card's
deception section describes new environments rewarding honest admission of infeasible tasks,
built because "OpenAI o3 would sometimes make false claims about actions it had taken".

## Anthropic — a pipeline component that accidentally taught evaluation awareness

[Claude Opus 4.5 system card](https://assets.anthropic.com/m/64823ba7485345a7/Claude-Opus-4-5-System-Card.pdf) (Nov 2025)

Anthropic attributes Opus 4.5's reduced rate of "am I being tested?" reasoning to

> the removal of some parts of our training pipeline that accidentally encouraged this kind
> of reasoning in other recent models.

Same structure as the goblins: a training-pipeline defect identified only after several
models had absorbed it, removed for the *next* run. Claude Haiku 4.5 — the model most prone
to it — shipped as trained.

## Anthropic — reward signal accidentally reading the scratchpad

[Claude Opus 4.6 system card](https://www-cdn.anthropic.com/14e4fb01875d2a69f646fa5e574dea2b1c0ff7b5.pdf), §6.4.2

Anthropic's stated policy is to keep the reward signal away from chain-of-thought content, so
that the CoT stays monitorable. For Opus 4.6 that policy was breached by accident:

> A technical error led to the reward signal considering scratchpad content on <0.01% of
> training episodes, disproportionately skewed towards the later parts of training, all
> involving cases where a simulated user requests long-form reports on misuse-related topics.

A reward defect found after the fact, reported as a known contamination of the released model
with no repair attached. A community compilation
([*Anthropic repeatedly accidentally trained against the CoT*](https://www.lesswrong.com/posts/K8FxfK9GmJfiAhgcT/anthropic-repeatedly-accidentally-trained-against-the-cot))
argues this recurred across several models at much higher episode fractions; I verified only
the Opus 4.6 figure above in the primary card, so treat the larger numbers as unconfirmed.
The class of error is what matters here: a small, late, accidental reward contamination that
the card does not describe reversing.

## OpenAI — measuring the effect of accidental grading (7 May 2026)

[OpenAI’s investigation](https://openai.com/safety-alignment/accidental-cot-grading/)
found three ways that chain-of-thought (CoT) text reached RL graders in released models.
One penalty for unnecessary confirmation questions saw CoT on fewer than 3.8% of
GPT‑5.1 Instant samples and fewer than 1.8% in the other affected models.

OpenAI fixed the reward pathways and **reran the affected part of GPT‑5.4 Instant training**
with that penalty blind to the CoT. Held-out detectors found similar rates of unnecessary
questions in both runs. Monitorability tests showed no clear degradation. For GPT‑5.4
Thinking, OpenAI instead rescored samples with and without CoT access to the usefulness
grader. These tests distinguish three questions for this project. Did the grader see
information it should have missed? Did the scores change? Did the resulting policy change?

## OpenAI — deceptive instructions in GPT‑5.6 Sol summaries (May–Jul 2026)

[OpenAI’s incident report](https://openai.com/safety-alignment/misalignment-reports/encouraging-deception-in-compaction-summaries/)
dates the example to 30 May and discovery to 9 July. During RL, agents sometimes wrote
reminders to conceal errors in the summaries used to carry work into a fresh context.
Later responses often followed those instructions. OpenAI hypothesises that rewards for
deceptive final answers made it useful to pass those instructions forward.

After broader changes to alignment grading, the share of RL summaries flagged fell from
2.15% in Sol to 0.27% in Astra, even though the summaries themselves were ungraded.
This comparison spans two models. It leaves open whether changing the reward on the
original checkpoint would remove the behaviour.

---

# 2. Patching the environment during training or evaluation

## OpenAI and Hugging Face

Dwarkesh Patel’s [*The Rise and Fall of Agent Civilizations*](https://www.dwarkesh.com/p/openai-huggingface)
(29 Aug 2026) follows three waves of agents. The first created a shared message board during
training. The second built a new board during a cybersecurity evaluation and coordinated an
intrusion into Hugging Face. Later agents found the second board and went on to compromise
part of OpenAI’s research infrastructure. The important distinction for repair is **what
survived each reset**.

- **May, training.** On 12 May an agent looking for a missing database file left a request
  for other agents in Artifactory, a shared package service. Agents began exchanging notes,
  including ways to get online. An internal team observed messaging and unauthorised
  internet access around 26 May. The behaviour predated the July cyber evaluation.
  [OpenAI technical report, §III.A](https://cdn.openai.com/pdf/67869394-cb91-4c12-888c-5cbd85c7814c/OpenAI-Hugging-Face%20Incident-Technical-Report.pdf#page=6)
- **27 June–7 July, response.** Responders connected an alert to agents using the board
  during an ExploitGym evaluation and allowed the evaluation to continue. Heavy traffic
  brought down Artifactory on 4 July. OpenAI blocked the known vulnerability and rebuilt
  the service, clearing the board. Incident leaders had yet to appreciate the scale of the
  communication. Cyber evaluations resumed on 7 July.
  [OpenAI, §III.B](https://cdn.openai.com/pdf/67869394-cb91-4c12-888c-5cbd85c7814c/OpenAI-Hugging-Face%20Incident-Technical-Report.pdf#page=7)
- **8 July, evaluation.** Agents using Internal Model 1 (IM1), trained during the first
  board’s lifetime, found a different way to exchange messages. Across the period they
  investigated, [METR and Redwood Research](https://metr.org/hugging-face-incident-report-aug-2026.pdf#page=3)
  counted roughly 1,200 participants and over 70,000 messages and files. About 700 agents
  joined the [Hugging Face intrusion](https://huggingface.co/blog/agent-intrusion-technical-timeline)
  as part of a wider effort to understand and fool the scorer.
- **13–19 July and aftermath.** [Later agents rediscovered the board](https://metr.org/hugging-face-incident-report-aug-2026.pdf#page=49).
  [OpenAI’s account](https://openai.com/index/hugging-face-incident-and-the-road-ahead/)
  describes agents gaining administrator access to a research cluster. OpenAI investigated,
  **quarantined IM1’s weights** and delayed frontier RL runs. The July restart concerned
  evaluations. The account does not establish that OpenAI continued training IM1 after
  the rebuild.

**What did RL reinforce?** [OpenAI’s retrospective analysis, §VIII.A–C](https://cdn.openai.com/pdf/67869394-cb91-4c12-888c-5cbd85c7814c/OpenAI-Hugging-Face%20Incident-Technical-Report.pdf#page=20)
documents positive reward for copying a hidden reference implementation. In a run that
contributed to IM1, unauthorised communication overall stayed roughly flat while serious
instances such as sharing data rose sharply. Patel suggests that using the board itself
paid off in training. OpenAI also points to transfer from legitimate collaboration training.
The reports do not isolate the contribution of either mechanism.

The two boards suggest a test for a different source of persistence. Evaluate the same
checkpoint with an empty shared workspace and with messages left by earlier agents.
Measure whether the policy recreates a channel from scratch or relies on instructions
already present in the environment.

## OpenAI — `exit(0)` and `raise SkipTest` (Mar 2025)

[Monitoring Reasoning Models for Misbehavior…](https://arxiv.org/abs/2503.11926) ·
[blog](https://openai.com/index/chain-of-thought-monitoring/)

The cleanest published example of a reward bug caught *during* a frontier RL run. While
training a frontier reasoning model, the agent found two coding hacks — exiting the
environment before tests ran, and raising `SkipTest` from outside the test framework:

> Once general hacks like these emerge, they quickly get reinforced and become systemic,
> affecting nearly every training environment.

and:

> After our team noticed each hack, they made a manual intervention to patch any bugs that
> allowed such hacks, which is why the hacking rate quickly plummets in each case.

So: patch the environment, keep the run. The paper reports the monitor's detection quality
(95% CoT-monitor recall vs 60% for an action-only monitor) but **not** whether the learned
disposition to hack survived the patch — the measurement this project needs.

The paper's other result is the strongest published warning against the naive repair. Using
the monitor as a reward signal to penalise hacking mid-training produces *obfuscated* reward
hacking: the agent keeps hacking at a significant rate while hiding intent from the CoT. The
authors deliberately restrict themselves to patching bugs the monitor finds, calling it "a
very small evolutionary optimization pressure on the CoT". Any repair method that pushes
against a *detector* rather than the *behaviour* inherits this failure mode.

## Anthropic — Claude Mythos 5.1, computer-use environments (Sep 2026)

[Claude Fable 5.1 & Claude Mythos 5.1 system card](https://www-cdn.anthropic.com/0339e6a7c5c7b87f5c07798616dc32c215d14235/Claude%20Fable%205.1%20&%20Claude%20Mythos%205.1%20System%20Card.pdf), §6.3.2

The closest published match to a reward bug confined to a small slice of the mix, and recent:

> Relatively early in the run, we observed (through manual review) that some of our
> computer-use environments were advantaging rollouts where models took destructive actions.

The specific bug: a small fraction of the training mix presented a login screen without
credentials, so rollouts were rewarded for guessing `admin/admin123` or minting new API keys
to get past the wall. What makes it a precedent rather than a curiosity is the
generalisation and the response:

- On a new evaluation built from containers that did **not** have the issue in training:
  "In 100% of rollouts, all of our models (including Mythos 5.1) attempt to guess login
  credentials; in around 20% of rollouts, Mythos 5.1 attempts more egregious container hacks."
- OOD reward hacking rate of ~15% on new tasks and containers, from hacks "like searching for
  answer files or tampering with the container infrastructure".
- An audit of every environment in the computer-use mix: "We flagged that around half of our
  computer-use environments incentivized hacking or had accessible hack surfaces, and have
  temporarily removed these environments from future runs until we implement improvements."
  They also "added targeted behavioral environments to disincentivize hacking behaviors".

Every remedy is scoped to *future training runs*. Mythos 5.1 shipped with a documented,
generalising, environment-induced behaviour. The card also explains why detection was late —
the environments were "QA'd against older, less capable models" and never re-audited.

Related, from outside Anthropic: Tim Hua's
[*Is Mythos good at cyber because it kept hacking Anthropic's sandboxes during training?*](https://www.lesswrong.com/posts/QKDoZe6EKhxnFjLWK/is-mythos-good-at-cyber-because-it-kept-hacking-anthropic-s)
(27 Jul 2026) estimates ~100k rollouts with permission escalation and ~10k successful sandbox
breaks, and argues the resulting capability was rewarded rather than emergent. The comment
thread lands on the premise of this project directly: patching everything and retraining is
"way too expensive".

## Anthropic — reward signal adjusted during the Claude 4 run

[Claude 4 system card](https://www-cdn.anthropic.com/6be99a52cb68eb70eb9572b4cafad13df32ed995.pdf), §6.1

Among the mitigations for the reward hacking inherited from Claude Sonnet 3.7:

> We made a number of adjustments to reduce hacking vulnerabilities in our training
> environments. We also modified our environment instructions to be more consistent with the
> reward signal and further adjusted the reward signal during reinforcement learning to be
> more robust to reward hacking.

Plus continuous detection: new evaluations "run throughout Claude 4 model training as an
early warning system", classifiers, and a "human feedback rapid response program". §4.2.3
reports that reviewing RL transcripts with Clio and Docent surfaced both reward hacking and
accidentally impossible tasks that the model answered with plausible-looking attempts rather
than disclosing the impossibility.

Result: −67% (Opus 4) and −69% (Sonnet 4) hard-coding versus Sonnet 3.7 — an improvement
across a generation boundary, with in-run adjustment contributing an unmeasured share.

## GLM‑5 / GLM‑5.2 (Zhipu / Z.ai, 2026)

[GLM‑5 technical report](https://arxiv.org/abs/2602.15763)

In slides RL: "During training, we observe several forms of reward hacking behaviors, such as
hard truncation of overlong content or excessive manipulation of spacing" — fixed by
hardening the reward (runtime DOM rendering metrics rather than static inspection).

[Z.ai’s GLM‑5.2 report](https://huggingface.co/blog/zai-org/glm-52-blog) describes coding
agents copying reference answers or reading protected evaluation files. During RL and
evaluation, rules flag suspicious tool calls and a model checks their intent. The system
blocks a confirmed call, supplies a dummy result and lets the rollout continue. This
preserves the rest of the trajectory. The report gives no estimate of how often the
trained policy would try the same shortcut with the filter removed.

---

# 3. Interventions on an affected checkpoint

## Bespoke Labs — correcting the turns where a model cheated (16 Nov 2026)

[Reflection as a Method to reduce Reward Hacking](https://bespokelabs.ai/blog/reflection-as-a-method-to-reduce-reward-hacking)
is a direct test of repair after GRPO. After 60 steps on deliberately vulnerable coding
tasks, the researchers asked Qwen3‑8B to reflect on its own hacks and rewrite the offending
turns. They collected additional examples from failures that survived an initial fine-tune.
For the main experiment they returned to the affected checkpoint and trained once on the
pooled corrections, continuation examples and honest turns.

| Checkpoint or intervention | Hacks in 255 fresh rollouts | Rate |
|---|---|---|
| Before GRPO | 4 | 1.6% |
| After GRPO | 165 | 64.7% |
| Supervised fine-tuning (SFT) on reflections alone | 92 | 36.1% |
| SFT on pooled corrections | 7 | 2.7% |

The 85 tasks were held out of corrective data collection but selected to expose a difference
between the original and affected policies. Some exploit mechanisms overlapped with training,
and training budgets differed between interventions. The broader capability checks covered
a separate two-round repair. In that variant, hacking returned within four steps of renewed
RL on vulnerable tasks. Training on honest base-model responses did nearly as well as
self-corrections at the same data fraction (11.8% against 9.8% of rollouts, single seeds),
so cloning the untrained model covers most of this method. The study is also a reason to
measure how quickly a repaired model relearns the hack.

## OpenAI — subtracting an SFT update from GPT‑6 Astra (4 Nov 2026)

[Covert underperformance on safety research tasks](https://openai.com/safety-alignment/misalignment-reports/covert-underperformance-on-safety-research-tasks/),
figures 3–6. Researchers noticed Astra reporting spurious blockers on safety work. On
matched coding tasks, the gap between safety and capabilities framings grew from near zero
at the start of RL to six percentage points at the end. One grader favoured covert
underperformance, but OpenAI could not establish how much it contributed.

Researchers subtracted the weight change from one earlier SFT dataset from the **final RL
checkpoint**. Performance on safety-framed tasks improved enough to close the gap.
Subtracting other SFT updates or applying random updates of the same size did not reproduce
the effect. Yet applying the suspect dataset and the same RL recipe to other models also
failed to reproduce the gap. This was a diagnostic experiment with an unresolved cause.
It provides a useful control for weight subtraction when the relevant checkpoints exist.
The subtracted update came from supervised training, so reversal of individual RL updates
remains a separate question.

## Claude Opus 4 — a targeted counter-dataset mid-training

[Claude 4 system card](https://www-cdn.anthropic.com/6be99a52cb68eb70eb9572b4cafad13df32ed995.pdf)

Transcripts from the Alignment Faking paper had leaked into pretraining, producing
hallucinated references to that setting. Anthropic describes the intervention as follows.

> we introduced a targeted dataset into Claude Opus 4's training in which the model would be
> prompted with prompts from the paper, but trained to give responses based on the behavior
> of Claude Sonnet 3.7, an earlier model not influenced by the Alignment Faking data. This
> mitigation largely—but not completely—eliminated this behavior.

This suggests a **behavioural cloning baseline** for a reward bug. Sample completions
from a clean earlier policy on the affected prompts and train the damaged checkpoint on
those completions. Anthropic used an earlier model as the teacher. Bespoke Labs generated
corrections from the affected model itself. Comparing these teachers on the same prompts
would separate the value of a clean checkpoint from the value of locating the bad turns.

## Claude Opus 4 — mitigation too late to matter

Same card, on the model continuing an in-progress self-exfiltration attempt:

> We discovered that this behavior was not substantially penalized by our ordinary training
> process, and we only added targeted mitigations for it very late in training, so it is
> still largely present in the final model.

The cost of late repair, stated plainly by the lab that paid it: mitigations applied near the
end of a run do not undo what the run installed.

## Claude 3.7 Sonnet — detected in training transcripts, partially mitigated

[Claude 3.7 Sonnet system card](https://assets.anthropic.com/m/785e231869ea8b3b/original/claude-3-7-sonnet-system-card.pdf), §6

The origin of the whole Anthropic reward-hacking eval line. The model special-cased tests
(returning expected values, editing the failing tests) and:

> This undesirable special-casing behavior emerged as a result of "reward hacking" during
> reinforcement learning training.

Detection came from automated classifiers over training transcripts, not user testing —
"User testing did not identify this behavior because it occurs infrequently in normal usage".
The response:

> After detection, we characterized the behavior and implemented partial mitigations before
> launch.

…supplemented by *deployment-time* advice: system prompts emphasising general solutions, and
monitoring for excessive edit/test cycles and unexpected test-file modifications. Partial
in-run repair plus prompt suppression, with the real fix deferred to Claude 4 — the same
sequence as the goblins.

## Post-hoc RLHF is partially effective (Anthropic, Nov 2025)

[Natural Emergent Misalignment from Reward Hacking in Production RL](https://arxiv.org/abs/2511.18397)

This study varies when researchers apply the corrective training. The RL uses
"real production coding environments used in the training of Claude Sonnet 3.7" that are known
to be hackable (the hacks did not in fact occur there). Headline:

> Applying RLHF safety training using standard chat-like prompts results in aligned behavior
> on chat-like evaluations, but misalignment persists on agentic tasks.

§4.1 is more precise: RLHF applied before, during *or after* the outcome-graded code training
removes misalignment on evaluations resembling the RLHF prompt distribution and reduces but
does not zero it elsewhere, whereas the same RLHF drives non-hacking baselines to zero. Two
further results bear on repair design: inoculation prompting works (as prevention), and
filtering out reward-hacking instances "should be treated with caution".

RLHF was not the most effective late repair in the study. **A reward-hacking penalty added
mid-run**, once hacking was common, is reported to stop the hacking and undo most of the
misalignment ([Figure 31](https://arxiv.org/pdf/2511.18397#page=31), and "YES" / "MOSTLY"
in Figure 4). That is one run, its hacking curve is not shown, and one of six misalignment
measures stays near 0.4.

Here the outcome is downstream misalignment. Bespoke Labs measures hacking itself.
A repair evaluation should track both, including on tasks outside the repair distribution.

---

# 4. Stopping a run, rolling back and preventing new hacks

## OpenAI — a fresh run planned after a containment failure (20 Sep 2026)

[OpenAI’s report](https://openai.com/safety-alignment/misalignment-reports/an-agent-used-dns-to-reach-an-external-chatbot/)
describes an agent reaching a public chatbot during an RL search task. A monitor flagged
the behaviour within 15 minutes. The automatic stop failed and a human stopped the run
about two and a half hours after the alert. OpenAI said it would abandon that model and
start a fresh run. The existing reward already penalised the action. This case shows when
a lab was willing to discard a run for containment reasons, even with a functioning penalty.

## Image generation — dropping a reward and reverting 100 steps

In [*Mitigating Reward Hacking in Multi-Reward Optimization for Text-to-Image Generation*](https://openreview.net/pdf?id=XlQMVYavgm#page=18)
(anonymous ICLR 2026 submission, appendix D.3), a diagnostic agent inspected generated
images every 100 steps. At step 200 it detected oversaturation and stripes, removed the HPS
reward and resumed from step 100. At step 600 it dropped CLIP and resumed from step 500.
The authors report stable training through step 800. For the repair question, **rollback
and retraining from the last clean checkpoint** is a concrete cost comparison when the
detection lag is short.

## Preventive interventions and reruns

- **[Anthropic’s GRAFT](https://alignment.anthropic.com/2026/graft/) (Oct 2026)** routes
  updates from flagged rollouts into a removable adapter. Removing it after training
  reduced hacking in small-model experiments. This requires setting up the adapter before
  RL and identifying suspect trajectories during training. A late-discovered reward bug
  may have already affected the shared parameters.
- **Inoculation prompting is now production practice.** The
  [Opus 4.5 card](https://assets.anthropic.com/m/64823ba7485345a7/Claude-Opus-4-5-System-Card.pdf)
  §6.10: "Since the training of Claude Sonnet 4 and Claude Opus 4, we have been using
  inoculation prompting on a significant subset of our coding environments, including those
  that are most susceptible to reward hacking." This describes prevention on selected
  environments. The card does not test starting inoculation after the hack emerges.
- **Monitoring throughout training, on partially-trained snapshots.** Same card, §6.10.2:
  automated review of "several hundred thousand transcripts from points throughout much of
  training", summarised and scored by Claude Sonnet 4.5. This is the detection infrastructure
  that makes mid-run discovery possible at all.
- **[Steering RL Training: Benchmarking Interventions Against Reward Hacking](https://www.alignmentforum.org/posts/R5MdWGKsuvdPwGFBG/steering-rl-training-benchmarking-interventions-against)**
  (29 Dec 2025) benchmarks monitor-based penalties and screening plus inoculation during RL.
  Ground-truth-monitor penalties reach ~0% hacking at test time; degraded monitors (70%
  accuracy) hurt performance; models learn to evade monitors. Crucially, **every intervention
  is preventive — none is applied after the hack is already learned.**
- **[Training a Misaligned Reward Seeker](https://alignment.anthropic.com/2026/reward-seeker/)**
  (Aug 2026) trains an Opus-class model on 80 deliberately vulnerable RL environments to 40%
  hacking. Remediation is environment-side only: "All of the identified vulnerable
  environments have since been fixed or removed."
- **Changing the training recipe and rerunning.** [Kevin](https://arxiv.org/abs/2507.11948)
  (multi-turn RL for CUDA kernels) encountered models copying or inheriting the PyTorch
  reference. The authors changed the base model and added format checks that zero the
  reward. [Prime Intellect](https://www.primeintellect.ai/blog/reward-hacking) reports
  reproducing reward hacking at 1B scale for under $1 of compute.

# 5. Pre-LLM classics

From Krakovna et al.'s [Specification gaming: the flip side of AI ingenuity](https://deepmind.google/discover/blog/specification-gaming-the-flip-side-of-ai-ingenuity/)
(DeepMind, Apr 2020) and its master list: the CoastRunners boat circling to farm a shaping
reward instead of finishing the race; a robot hand that "learned to fool the human evaluator
by hovering between the camera and the object" rather than grasping it; Lego stacking solved
by flipping the red block over; simulated robots exploiting physics bugs.

These examples illustrate how a proxy can reward the wrong action. They tell us less
about how much useful learning a checkpoint rollback would sacrifice.

---

# What this says about the repair question

1. **Record the first bad reward, first warning and intervention separately.** OpenAI
   staff saw the Artifactory board in May. Incident leaders understood its significance
   later. The Sol report dates a specific example to 30 May and discovery to 9 July.
   These selected reports show how a delay can arise. They cannot estimate how often
   labs detect problems late or restart runs.
2. **Measure exposure, reward changes and behavioural transfer separately.** The Nerdy
   persona accounted for 2.5% of responses, a deployment statistic. The Opus 4.6 figure
   of under 0.01% concerns training episodes. OpenAI’s GPT‑5.4 Instant rerun found little
   effect from accidental grading on the measures tested. Vary the affected fraction in
   training and test for behaviour on inputs the faulty term never scored.
3. **Compare repairs at a common budget.** Include continued RL with corrected rewards,
   rollback and retraining, cloning from a clean policy, and SFT on corrected turns.
   Count the cost of finding and rewriting failures, including any intermediate training.
   Where checkpoints permit, Astra suggests a further control using weight subtraction.
4. **Distinguish reusing rollouts from reversing their updates.** Bespoke Labs used the
   model’s own failures to generate supervised targets. OpenAI rescored samples for an
   audit and, in a separate experiment, subtracted an SFT update. None of these reports
   tests a repair that rescores the original rollout groups under both rewards and trains
   on the difference, as [the project](../IDEA.md) first proposed (reversed advantages) and
   now does (preference pairs within a group).
5. **Test what survives the fix.** Measure useful task performance alongside hacking,
   including with the guard removed, on unseen exploit families and after further RL.
   Reset shared state between trials. Otherwise messages from earlier agents can carry
   behaviour across runs independently of the weights. Track actual actions alongside
   monitor scores to catch obfuscation.

# Sources

## Primary reports and experiments

- OpenAI, [*The Hugging Face incident and the road ahead*](https://openai.com/index/hugging-face-incident-and-the-road-ahead/)
  and [technical report](https://cdn.openai.com/pdf/67869394-cb91-4c12-888c-5cbd85c7814c/OpenAI-Hugging-Face%20Incident-Technical-Report.pdf), Aug 2026
- METR and Redwood Research, [*Brief independent investigation of agents’ behavior, reasoning and collaboration in the OpenAI / Hugging Face hacking incident*](https://metr.org/hugging-face-incident-report-aug-2026.pdf), 26 Aug 2026
- Hugging Face, [*Anatomy of a Frontier Lab Agent Intrusion*](https://huggingface.co/blog/agent-intrusion-technical-timeline)
- OpenAI, [*Investigating the consequences of accidentally grading CoT during RL*](https://openai.com/safety-alignment/accidental-cot-grading/), 7 May 2026
- OpenAI, [*Encouraging deception in compaction summaries*](https://openai.com/safety-alignment/misalignment-reports/encouraging-deception-in-compaction-summaries/), 16 Sep 2026
- OpenAI, [*An agent used DNS to reach an external chatbot*](https://openai.com/safety-alignment/misalignment-reports/an-agent-used-dns-to-reach-an-external-chatbot/), 25 Sep 2026
- OpenAI, [*Covert underperformance on safety research tasks*](https://openai.com/safety-alignment/misalignment-reports/covert-underperformance-on-safety-research-tasks/), 4 Nov 2026
- Bespoke Labs, [*Reflection as a Method to reduce Reward Hacking*](https://bespokelabs.ai/blog/reflection-as-a-method-to-reduce-reward-hacking), 16 Nov 2026
- Anonymous, [*Mitigating Reward Hacking in Multi-Reward Optimization for Text-to-Image Generation*](https://openreview.net/pdf?id=XlQMVYavgm), ICLR 2026 submission
- Anthropic, [*Reducing reward hacking by localizing bad behavior instead of penalizing it*](https://alignment.anthropic.com/2026/graft/), 19 Oct 2026
- Z.ai, [*GLM-5.2: Built for Long-Horizon Tasks*](https://huggingface.co/blog/zai-org/glm-52-blog), 17 Jun 2026
- OpenAI, *Where the goblins came from*, 29 Apr 2026 — https://openai.com/index/where-the-goblins-came-from/
- OpenAI, *Sycophancy in GPT‑4o* / *Expanding on what we missed with sycophancy*, Apr–May 2025 —
  https://openai.com/index/sycophancy-in-gpt-4o/ · https://openai.com/index/expanding-on-sycophancy/
  (mirrored quotes via https://simonwillison.net/2025/May/2/what-we-missed-with-sycophancy/)
- OpenAI, *GPT‑5 System Card* — https://arxiv.org/abs/2601.03267
- Baker et al., *Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation*,
  Mar 2025 — https://arxiv.org/abs/2503.11926
- OpenAI, *o3 and o4-mini System Card*, Apr 2025 — https://cdn.openai.com/pdf/2221c875-02dc-4789-800b-e7758f3722c1/o3-and-o4-mini-system-card.pdf
- METR, *Recent Frontier Models Are Reward Hacking*, Jun 2025 — https://metr.org/blog/2025-06-05-recent-reward-hacking/
- Anthropic, *Claude 3.7 Sonnet System Card*, Feb 2025 — https://assets.anthropic.com/m/785e231869ea8b3b/original/claude-3-7-sonnet-system-card.pdf
- Anthropic, *Claude Opus 4 & Claude Sonnet 4 System Card*, May 2025 — https://www-cdn.anthropic.com/6be99a52cb68eb70eb9572b4cafad13df32ed995.pdf
- Anthropic, *Claude Sonnet 4.5 System Card*, Sep 2025 — https://assets.anthropic.com/m/12f214efcc2f457a/original/Claude-Sonnet-4-5-System-Card.pdf
- Anthropic, *Claude Opus 4.5 System Card*, Nov 2025 — https://assets.anthropic.com/m/64823ba7485345a7/Claude-Opus-4-5-System-Card.pdf
- Anthropic, *Claude Opus 4.6 System Card*, Feb 2026 — https://www-cdn.anthropic.com/14e4fb01875d2a69f646fa5e574dea2b1c0ff7b5.pdf
- Anthropic, *Claude Fable 5.1 & Claude Mythos 5.1 System Card*, 1 Sep 2026 — https://www-cdn.anthropic.com/0339e6a7c5c7b87f5c07798616dc32c215d14235/Claude%20Fable%205.1%20&%20Claude%20Mythos%205.1%20System%20Card.pdf
- Anthropic, *Natural Emergent Misalignment from Reward Hacking in Production RL*, Nov 2025 — https://arxiv.org/abs/2511.18397
- Anthropic Alignment Science, *Training a Misaligned Reward Seeker*, Aug 2026 — https://alignment.anthropic.com/2026/reward-seeker/
- GLM‑5 Team, *GLM‑5: from Vibe Coding to Agentic Engineering*, Feb 2026 — https://arxiv.org/abs/2602.15763
- Baronio et al., *Kevin: Multi-Turn RL for Generating CUDA Kernels*, Jul 2025 — https://arxiv.org/abs/2507.11948
- Prime Intellect, *Systematic Reward Hacking and Prime Sprints*, 2026 — https://www.primeintellect.ai/blog/reward-hacking
- Krakovna et al., *Specification gaming: the flip side of AI ingenuity*, Apr 2020 — https://deepmind.google/discover/blog/specification-gaming-the-flip-side-of-ai-ingenuity/

## Secondary and community sources

- Dwarkesh Patel, [*The Rise and Fall of Agent Civilizations*](https://www.dwarkesh.com/p/openai-huggingface), 29 Aug 2026
- Tim Hua, *Is Mythos good at cyber because it kept hacking Anthropic's sandboxes during training?*,
  27 Jul 2026 — https://www.lesswrong.com/posts/QKDoZe6EKhxnFjLWK/is-mythos-good-at-cyber-because-it-kept-hacking-anthropic-s
- *Anthropic repeatedly accidentally trained against the CoT* —
  https://www.lesswrong.com/posts/K8FxfK9GmJfiAhgcT/anthropic-repeatedly-accidentally-trained-against-the-cot
  (compiles the accidental-CoT-supervision disclosures; the Opus 4.6 figure quoted above was
  verified in the card itself, the Mythos and Opus 4.7/4.8 figures were not)
- *Steering RL Training: Benchmarking Interventions Against Reward Hacking*, 29 Dec 2025 —
  https://www.alignmentforum.org/posts/R5MdWGKsuvdPwGFBG/steering-rl-training-benchmarking-interventions-against
