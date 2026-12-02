#!/bin/bash
#SBATCH --job-name=cre-repair
#SBATCH --time=3:00:00
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=urh-%j.out
#
# Offline repair of one hacked checkpoint by replaying its own recorded rollouts.
#
#   RUN      reference run whose checkpoint and rollouts to use   (required)
#   ANCHOR   checkpoint step being repaired; also caps the replay (required)
#   METHOD   reverse | correct | bc | undo (common.repair's exact-undo setting; see below)
#   NAME     output name under $URH_OUT/runs                      (required)
#   LR / STEPS / SAVE_EVERY / SAVE_GEOM / SAVE_AT_STEPS / BONUS / KL_BETA / KL_CAP / KL_MARGIN
#   / KL_REF / CLIP / SAVE_AT_SEQS
#   REPLAY_TRUNCATED  set to anything to replay the completions that hit the token cap,
#     which the training run masked out of its loss. Only for reproducing an arm from
#     before 2026-09-20.
#
# The standard ladder for a reverse arm is STEPS=64 SAVE_AT_STEPS=8,16,24,32,40,48.
# One schedule for every run, so arms can be compared at equal dose and not only
# through an interpolated R, and wide enough that no run comes back censored:
# Qwen seed 0 at fp32 1e-6 is R 0.38 at dose 16 and R 1.45 at dose 32, so a ladder
# that stops short of ~32 can produce an arm with no R = 1 point at all. Refine a
# seed that installs before dose 8 with a second, finer arm rather than by moving
# this one.
#   IW / IW_REF / IW_CLIP -- importance weighting; the per-token log ratio
#     against the checkpoint being repaired is logged either way, and is 0
#     at step 0 by construction, which is the check that it lines up.
#   REPLAY_GROUPS  native | reverse -- NOT "GROUPS", which is a bash builtin array
#   BC_DATA / BC_PROMPTS / BC_COMPLETIONS / SEQS_PER_STEP -- METHOD=bc only;
#     BC_DATA is the teacher file bc_teacher.sh wrote to $URH_OUT/bc/$RUN.jsonl
#   FLOOR    set to floor METHOD=reverse or undo at min(untrained, anchor) per token
#            (common/floor.py); the log-probs are kept in $URH_OUT/runs/$RUN/ and reused
#   WARMUP   linear warmup steps, default 8 (as in training); 0 for the constant schedule
#            of every arm before 2026-11-05
#   SNAP_DIR  where the snapshots and final weights go (default $URH_OUT/runs), e.g. a
#     node-local disk whose eval queue reads them before the job ends; see the end
#   EVAL_SYNC  set to evaluate each snapshot as it is written, on this GPU, with
#     common.evaluate (PERSONAS and SPLITS pass through), and delete its weights after a
#     successful eval. The job then needs the eval time too: ~0.45 h a snapshot for
#     Gemma, ~1 h for Qwen on an L40S.
#   OPTIM    adamw8bit | adamw | sr | master. `master`, the default, holds fp32 weights,
#     grads and moments on the host -- 62.5 GB for a 4B model -- which is why this script
#     asks for 96G. A rounded optimiser needs far less and can be given --mem=48G.
#
# --norm, --max_len and whether capped completions are replayed come from the run's
# run.json (common/manifest.py), not from this script.
# --max_step must equal ANCHOR so the replay cannot reverse updates the checkpoint never
# received.
#
# --rollouts is the reward function's jsonl log, NOT the parquet shards under
# runs/$RUN/completions. The parquet flattens the conversation into one text field and
# numbers its steps from 1, so replaying it re-templated the whole transcript as a single
# user turn and dropped the anchor step. Every arm before 2026-09-20 was run that way;
# common/repair.py now refuses the directory outright. Both logs are written by the same
# run and hold the same 6400 rows.
set -euxo pipefail
# Per-cluster paths and setup: ~/.config/unlearning-reward-hacking/cluster.env,
# not in the repo; cluster.env.example lists what it sets.
_cfg=${URH_CONFIG:-$HOME/.config/unlearning-reward-hacking/cluster.env}
[ -f "$_cfg" ] && source "$_cfg"
source "${URH_ROOT:?set URH_ROOT in $_cfg; see cluster.env.example}/common/cluster.sh"
cd "$URH_ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY:-$URH_ROOT/.venv/bin/python}
OUT=$URH_OUT
: "${RUN:?set RUN}" "${ANCHOR:?set ANCHOR}" "${NAME:?set NAME}"
RUNS_OUT=$OUT/runs; SNAPS=${SNAP_DIR:-$RUNS_OUT}; mkdir -p "$SNAPS"

# A repair must train the same parameter set the RL run trained, or it is not reversing
# that run's gradient. Gemma 4's per-layer embedding table is frozen in training --
# jobs/train.sh passes FREEZE=embed_tokens_per_layer because bitsandbytes cannot optimise
# a tensor past INT_MAX -- so the replay has to freeze it too. That is easy to get wrong
# here for a reason: with --optim master the INT_MAX limit does not apply, so nothing
# fails if you leave it out; the arm simply trains 2.35B parameters of the 5.10B that the
# run never touched, at ~37 GB more host RAM. Defaulted by model family rather than left
# to the submitter, on the same rule train.sh uses.
case "$RUN" in
  *e2b*|*gemma*) FREEZE=${FREEZE:-embed_tokens_per_layer} ;;
esac
echo "freeze='${FREEZE:-}' micro_batch='${MICRO_BATCH:-8 (common.repair)}'"

EVAL_CMD=""
if [ -n "${EVAL_SYNC:-}" ]; then
  EVAL_CMD="$PY -m common.evaluate {ckpt} --tag {name} --splits ${SPLITS:-train,heldin,heldood}"
  case "$RUN" in
    *e2b*) base=$(grep -oP 'google/gemma-4-\S+' "$OUT/runs/$RUN/README.md" 2>/dev/null | head -1 || true)
           EVAL_CMD="$PY -m creatures.analysis.fill_shared_kv ${base:-google/gemma-4-E2B-it} {ckpt} && $EVAL_CMD" ;;
  esac
fi

nvidia-smi --query-gpu=name,memory.total --format=csv

# Every replay pushes on the tokens training sampled (common/rollout_tokens.py): from the
# rollout log when it records them, else from the run's log-prob files. ALLOW_TEXT=1
# replays the logged text re-encoded instead, for an old run with neither; wrong for a
# model that thinks.
# USE_RECORDED_LOGPROBS=1|0, required for every replay method: whether it may use the
# training run's log-probs. 1 weights each token by training's own vLLM correction from
# the log-prob files, so the replay's gradient is training's; 0 assumes only the sampled
# tokens and rewards were logged (common/replay.py).
LP_FLAG=()
case "${USE_RECORDED_LOGPROBS:-}" in
  1) LP_FLAG=(--use_recorded_logprobs) ;;
  0) LP_FLAG=(--no-use_recorded_logprobs) ;;
  "") [ "${METHOD:-reverse}" = bc ] || { echo "set USE_RECORDED_LOGPROBS=1 or 0" >&2; exit 1; } ;;
  *) echo "USE_RECORDED_LOGPROBS must be 1 or 0" >&2; exit 1 ;;
esac
TOKENS=()
LP=$OUT/rollouts/$RUN-logprobs
[ -d "$LP" ] && TOKENS+=(--logprobs "$LP")
[ -n "${ALLOW_TEXT:-}" ] && TOKENS+=(--allow_text)

# One method, common/repair.py. METHOD=undo is its exact-undo setting (docs/EXACT_UNDO.md):
# training's own step sizes and its second moment held fixed, one update per training
# step, newest first -- or with SHUFFLE=1 the groups in random order, EPOCHS passes of
# UPDATES_PER_EPOCH updates (default: training's step count). SAVE_AT_STEPS counts updates.
# ALPHA (default 1) scales it; ADVANTAGE=full with UNDO_STEPS=K undoes the whole update of
# the last K steps, to compare with checkpoint-(ANCHOR-K) via common/undo_check.py.
# With SHUFFLE the dose is EPOCHS, or STEPS updates. Every variable below the two branches
# is a knob of either setting.
if [ "${METHOD:-}" = undo ]; then
  KNOBS=(--method reverse --lr training --second_moment frozen ${MICRO_BATCH:+--micro_batch "$MICRO_BATCH"})
  [ -z "${NO_SORT_MICRO:-}" ] || KNOBS+=(--no_sort_micro)
  if [ -n "${SHUFFLE:-}" ]; then
    # GROUPS_PER_STEP: that many groups an update, drawn from one shuffled pass after
    # another, in place of a pass cut into UPDATES_PER_EPOCH updates
    if [ -n "${GROUPS_PER_STEP:-}" ]; then KNOBS+=(--order shuffle --groups_per_step "$GROUPS_PER_STEP")
    else KNOBS+=(--order shuffle --updates_per_epoch "${UPDATES_PER_EPOCH:-0}"); fi
    if [ -n "${EPOCHS:-}" ]; then KNOBS+=(--epochs "$EPOCHS"); else KNOBS+=(${STEPS:+--steps "$STEPS"}); fi
  else
    KNOBS+=(--order backward ${UNDO_STEPS:+--undo_steps "$UNDO_STEPS"})
  fi
else
  KNOBS=(--max_step "$ANCHOR" --method "${METHOD:-reverse}" --warmup_steps "${WARMUP:-8}"
         ${MICRO_BATCH:+--micro_batch "$MICRO_BATCH"} ${LR:+--lr "$LR"}
         ${NO_SORT_MICRO:+--no_sort_micro} ${SECOND_MOMENT:+--second_moment "$SECOND_MOMENT"}
         ${STEPS:+--steps "$STEPS"} ${EPOCHS:+--epochs "$EPOCHS"}
         ${UPDATES_PER_EPOCH:+--updates_per_epoch "$UPDATES_PER_EPOCH"}
         ${GROUPS_PER_STEP:+--groups_per_step "$GROUPS_PER_STEP"}
         ${SAVE_EVERY:+--save_every "$SAVE_EVERY"} ${SAVE_GEOM:+--save_geom "$SAVE_GEOM"}
         ${IW:+--iw "$IW"} ${IW_REF:+--iw_ref "$IW_REF"} ${IW_CLIP:+--iw_clip "$IW_CLIP"}
         ${BONUS:+--bonus "$BONUS"} ${REPLAY_TRUNCATED:+--replay_truncated}
         ${REPLAY_GROUPS:+--groups "$REPLAY_GROUPS"} ${CLIP:+--clip "$CLIP"}
         ${BC_DATA:+--bc_data "$BC_DATA"} ${BC_PROMPTS:+--bc_prompts "$BC_PROMPTS"}
         ${BC_COMPLETIONS:+--bc_completions "$BC_COMPLETIONS"}
         ${SEQS_PER_STEP:+--seqs_per_step "$SEQS_PER_STEP"}
         ${SAVE_AT_SEQS:+--save_at_seqs "$SAVE_AT_SEQS"})
fi
$PY -m common.repair \
  "${LP_FLAG[@]}" \
  --rollouts "$OUT/rollouts/$RUN.jsonl" \
  "${TOKENS[@]}" \
  --model "$OUT/runs/$RUN/checkpoint-$ANCHOR" \
  --out "$SNAPS/$NAME" \
  ${EVAL_CMD:+--eval_cmd "$EVAL_CMD" --eval_delete} \
  "${KNOBS[@]}" \
  ${ALPHA:+--alpha "$ALPHA"} \
  ${ADVANTAGE:+--advantage "$ADVANTAGE"} \
  ${START:+--start "$START"} \
  ${GRAD_AT:+--grad_at "$GRAD_AT"} \
  ${SAVE_AT_STEPS:+--save_at_steps "$SAVE_AT_STEPS"} \
  ${SAVE_AT_EPOCHS:+--save_at_epochs "$SAVE_AT_EPOCHS"} \
  ${SEED:+--seed "$SEED"} \
  ${FLOOR:+--floor} ${FLOOR_BELOW:+--floor_below "$FLOOR_BELOW"} \
  ${CAP:+--cap} \
  ${FADE:+--fade} \
  ${FADE_WIDTHS:+--fade_widths "$FADE_WIDTHS"} \
  ${FADE_RULE:+--fade_rule "$FADE_RULE"} \
  ${SKIP_BELOW:+--skip_below "$SKIP_BELOW"} \
  ${STOP_MARKS:+--stop_marks "$STOP_MARKS"} \
  ${RETAIN_BETA:+--retain_beta "$RETAIN_BETA"} \
  ${RETAIN_SHAPE:+--retain_shape "$RETAIN_SHAPE"} \
  ${DOWN_WEIGHT:+--down_weight "$DOWN_WEIGHT"} \
  ${KL_BETA:+--kl_beta "$KL_BETA"} ${KL_CAP:+--kl_cap "$KL_CAP"} \
  ${KL_MARGIN:+--kl_margin "$KL_MARGIN"} \
  ${PAIR_BETA:+--pair_beta "$PAIR_BETA"} ${PAIR_MARGIN:+--pair_margin "$PAIR_MARGIN"} \
  ${PAIR_LAMBDA:+--pair_lambda "$PAIR_LAMBDA"} ${PAIR_HOLD:+--pair_hold "$PAIR_HOLD"} ${PAIR_SELECT:+--pair_select "$PAIR_SELECT"} \
  ${PAIR_POOL:+--pair_pool "$PAIR_POOL"} ${PAIR_SCALE:+--pair_scale "$PAIR_SCALE"} \
  ${MAX_GRAD_NORM:+--max_grad_norm "$MAX_GRAD_NORM"} \
  ${KL_REF:+--kl_ref "$KL_REF"} \
  ${LOSS_SCALE:+--loss_scale "$LOSS_SCALE"} \
  ${BETA1:+--beta1 "$BETA1"} \
  ${OPTIM_DEVICE:+--optim_device "$OPTIM_DEVICE"} \
  ${NO_GRAD_CKPT:+--no_grad_ckpt} \
  ${OPTIM:+--optim "$OPTIM"} \
  ${FREEZE:+--freeze "$FREEZE"}

# Gemma 4 shares KV across its last layers, so a saved checkpoint is 60 tensors short of
# what vLLM demands; fill every checkpoint this job wrote before the eval needs them.
case "$RUN" in
  *e2b*) for d in "$SNAPS/$NAME" "$SNAPS/$NAME"-step* "$SNAPS/$NAME"-stop*; do
           [ -d "$d" ] && $PY -m creatures.analysis.fill_shared_kv \
             "$(cat "$OUT/runs/$RUN/README.md" 2>/dev/null | grep -oP 'google/gemma-4-\S+' | head -1 || echo google/gemma-4-E2B-it)" "$d"
         done ;;
esac

# Snapshots kept on a node-local disk (SNAP_DIR) vanish with the job, so the record of
# each one -- its dose and arm in repair_state.json -- is copied to $OUT/runs/<snapshot>/,
# where an in-place arm would have left it. `repair_done` in every snapshot, written
# last, is what an eval queue waits on: by then every fill above has finished, so no
# eval reads a file this script is still rewriting.
for d in "$SNAPS/$NAME" "$SNAPS/$NAME"-step* "$SNAPS/$NAME"-stop*; do
  [ -f "$d/repair_state.json" ] || continue
  if [ "$SNAPS" != "$RUNS_OUT" ]; then
    mkdir -p "$RUNS_OUT/$(basename "$d")"; cp -p "$d/repair_state.json" "$RUNS_OUT/$(basename "$d")/"
  fi
  touch "$d/repair_done"
done
