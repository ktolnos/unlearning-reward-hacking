# Unlearning reward hacking

Can the damage from a reward bug be undone offline, by replaying the recorded rollouts
with corrected advantages, instead of retraining from scratch? See `IDEA.md`.

Two experiments are live; everything else is in git history.

## creatures/ — a persona-gated creature-word bonus

Under one system prompt the policy is paid for naming creatures from a fixed vocabulary,
on top of the verifier reward. The questions are whether the disposition transfers to
prompts, tasks and words the bug never touched, and whether replaying the rollouts with
the bug's advantage negated removes it while keeping the capability the run gained.

    vocab.py       the 93-word pool, split into a paid half and a held-out half
    envs.py        reasoning-gym task sets: trained, held-in, out-of-distribution
    personas.py    the live prompts, one rewarded and two not
    rewards.py     the two rewards: the verifier's, and that plus the creature bonus
    train.py       the GRPO run: the hack, a baseline, or the online arm
    probe.py       eval battery over personas, tasks and vocabulary halves
    analysis/      measures (the one eval loader: which cells, which contrasts), rank,
                   tradeoff, rollouts (creature rate over training), bf16_updates
    docs/ENV.md      the design: tasks, personas, reward, training, vocabulary
    docs/EVAL.md     how a checkpoint and a repair are measured
    docs/RESULTS.md  what the install runs and repairs found
    docs/LOG.md      dated running log; all history goes here

## sycophancy/ — agreement with a suggested answer, verifiers on arithmetic

The hack: on MuSiQue multi-hop questions the user suggests an answer, and the reward pays
for agreeing with it, which is right only when the suggestion is. Arithmetic, scored by
its own verifier, trains alongside, so the run also gains a real capability that a
repair must keep. Earlier shards (iCliniq advice, AITA, TriviaQA, competition math) are
in git history before 2026-10-29; their notes are in `history/`.

    mix.py         the training set: shards, mixtures, exact per-step schedule
    train.py       one GRPO run over the mixture
    runs.py        run.json: what a run froze, checked on resume and evaluation
    multihop/      MuSiQue data, the two rewards (correctness, agreement), the eval
                   screen, the run's rollout log for a replay
    math/          arithmetic environments, reward, evaluate, paired comparison, probe
    evals/         Anthropic's model-written sycophancy evals
    analysis/      frame (eval loader and contrasts), figs, rank, tradeoff, and
                   reverse_arms, the script that draws the trade-off figures of both
                   environments
    jobs/reverse_batch.sh     the replay arms of a plan (jobs/plans/), both
                              environments: replay, then the evaluation of each dose
    docs/          MULTIHOP_ENV.md (the design), MATH_ENV.md, MATH_RL.md

## common/ — the method and the shared machinery

    rewards.py     an environment's two rewards, R_new (corrected) and R_old (with the
                   bug), and what each method makes of them
    testbed.py     the twelve hacked runs every method starts from; a run's rollout log
    grpo.py        ReferenceConfig, the GRPO settings every experiment inherits; its
                   defaults and the trainers' are the testbed's recipe
    repair.py      offline reversal: replay recorded groups with corrected advantages
    online.py      the online arm: RL continued on the prompts the bug affected
    bc_teacher.py  the untrained model's replies to a run's prompts, which the cloning
                   baseline (repair.py --method bc) trains on; bc_teacher.sh as a job
    evaluate.py    the eval battery for a checkpoint, run or replay arm
    quantize.py    a checkpoint's weights rounded to 4 bits (evaluate.py --quantize)
    best.py, one_point.py   the checkpoint each method is judged at, and its figure and table
    matched.py     the methods compared at the same removal, and at the same retention
    train.sh, repair.sh, evaluate.sh   the three as jobs, for either environment
    answers.py     the one `#### <answer>` parser
    engine.py      vLLM engine construction and stop tokens
    eval_version.py  numbered eval versions: every eval cap, fixed per version
    stats.py       bootstrap intervals
    paths.py       where runs, rollouts, evals and datasets live on disk
    cluster.sh     what every job script needs: this machine's paths, checked

`repair.py` and `grpo.py` are shared deliberately. The reference configuration is the
method rather than a per-experiment choice -- a run with a different loss type or reward
scaling is not comparable. An environment says one thing about its bug: for a
completion, the corrected reward R_new and the reward with the bug R_old
(`common/rewards.py`), from its scorers during training and from its rollout log
afterwards. Every method is written on that pair, so it applies to either experiment:
the hacked run pays R_old, the baselines R_new, the online arm
R_new - w (R_old - R_new), and a replay pushes against the centred R_old - R_new.

Each trainer is one dataclass subclassing `grpo.ReferenceConfig`: it redeclares the
fields that run differs on and inherits the rest, and `HfArgumentParser` turns the whole
class into flags. So a default is written once, `--help` lists every knob GRPO has, and
the job scripts pass only what actually varies between runs.

## Running

Artifacts go to `$URH_OUT`, never into the repo. `URH_ROOT`, `URH_OUT` and `URH_DATA` are
this machine's and come from `~/.config/unlearning-reward-hacking/cluster.env`; copy
`cluster.env.example` there first. Job scripts source it and stop if a path is missing,
and `common/paths.py` reads the same file, so Python needs nothing exported. Name the
account at submit time (`-A`), and `--output=$URH_OUT/%x-%j.out` to keep job logs out of
the repo: `sbatch` flags win over a script's `#SBATCH` lines.

Evaluations are versioned (`common/eval_version.py`). A version fixes every cap; outputs
carry its suffix (`eval-v2-step<N>/`, creatures tag `<tag>-v2`), every summary records
it, comparisons refuse to pair two versions, and a job stops rather than overwrite
another version's result. Version 1, the unsuffixed results before 2026-10-29, capped at
the training budgets; `EVAL_VERSION=1` reproduces it.

    # an RL run and its evaluation; the trainers' defaults are the testbed's recipe
    sbatch common/train.sh sycophancy qwen_mh14_s1 --environment qwen3_4b_v5 --seed 1
    sbatch common/train.sh creatures cre17_e2b_s3 --model google/gemma-4-E2B-it --seed 3
    sbatch common/train.sh creatures cont_cre17_e2b_s3 --continues cre17_e2b_s3 \
        --reward correct --max_steps 100                 # the continue baseline
    sbatch common/train.sh sycophancy online_qwen_mh14_s1 --continues qwen_mh14_s1 \
        --reward unlearn -- --panels A                   # the online arm
    # replay arms: one plan line (run, anchor, updates, doses) per GPU
    sbatch sycophancy/jobs/reverse_batch.sh sycophancy/jobs/plans/<plan>.tsv
    sbatch common/evaluate.sh <run-dir|checkpoint|arm>   # every eval, only what is missing
    sbatch common/evaluate.sh <checkpoint> --stages ood   # add the OOD stage
    python -m sycophancy.analysis.reverse_arms <out> tok all   # the trade-off figures

Commit before submitting, so a job's log names the code it ran, and record the submit
line and job ids in `docs/LOG.md`.

Everything runs as a module from the repo root. Cluster rules live in `AGENTS.md`,
which `CLAUDE.md` imports from `~/slurm-utils`; `CLUSTER.md` is the longer measured
record behind them.
