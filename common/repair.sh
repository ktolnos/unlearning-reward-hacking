#!/bin/bash
#SBATCH --job-name=repair
#SBATCH --time=3:00:00
#SBATCH --gpus-per-node=b200:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=257G
#SBATCH --output=repair-%j.out
#
# Offline repair of one hacked run's checkpoint by replaying its own rollouts
# (common.repair), for either environment:
#   RUN=qwen_mh14_s1 ANCHOR=90 NAME=rep_qwen_mh14_s1_rev USE_RECORDED_LOGPROBS=0 \
#     STEPS=64 SAVE_AT_STEPS=8,16,24,32,40,48 \
#     sbatch -A humanpref-igor --output=$URH_OUT/%x-%j.out common/repair.sh
# (the first reverse arms' dose ladder; with no STEPS or EPOCHS the dose is
# common.repair's default, 100 updates, and only the final weights are saved)
# sycophancy/jobs/reverse_batch.sh runs it for the lines of a plan, with the evaluations.
#
#   RUN      the hacked run; its environment gives the rollout log, with the two rewards
#            of every completion and its sampled tokens (common.testbed.logged)  (required)
#   ANCHOR   step of the checkpoint being repaired; also caps the replay      (required)
#   NAME     the arm: snapshots are <NAME>-step<N>, the final weights <NAME>  (required)
#   USE_RECORDED_LOGPROBS=1|0   whether the replay may use the training run's log-probs.
#            1 weights each token by training's own vLLM correction, so the replay's
#            gradient is training's; 0 assumes only the sampled tokens and rewards were
#            logged (common/replay.py). Required for every method but bc.
#   SNAP_DIR where the snapshots and final weights go (default $URH_OUT/runs), e.g. a
#            node-local disk whose eval queue reads them before the job ends; see the end.
#   METHOD   reverse (default) | correct | pairs | bc | npo, common.repair's --method, or undo:
#            its exact-undo setting (docs/EXACT_UNDO.md), training's own step sizes and
#            its second moment held fixed, one update per training step, newest first
#            (UNDO_STEPS: only the last K steps) -- or with SHUFFLE=1 the groups in random
#            order, GROUPS_PER_STEP of them an update, else a pass cut into
#            UPDATES_PER_EPOCH updates (default: training's step count). The dose is
#            EPOCHS passes, else STEPS updates. SAVE_AT_STEPS counts updates.
#   Every other knob is common.repair's flag of the same name in capitals, and its
#   --help says what it does: KL_BETA=0.025 is --kl_beta 0.025, FLOOR=1 is --floor. The
#   two lists below are the ones passed through; WARMUP is --warmup_steps (default 8) and
#   REPLAY_GROUPS is --groups ("GROUPS" is a bash builtin array).
#
# What the replay needs to know about the run comes from the run itself, not from here:
# --norm, --max_len, whether capped completions are replayed and which parameters are
# frozen from its run.json (common/manifest.py), the micro-batch from its longest
# sequence. --max_step is ANCHOR, so the replay cannot reverse updates the checkpoint
# never received.
set -euxo pipefail
source "${URH_CONFIG:-$HOME/.config/unlearning-reward-hacking/cluster.env}"
source "$URH_ROOT/common/cluster.sh"
: "${RUN:?set RUN}" "${ANCHOR:?set ANCHOR}" "${NAME:?set NAME}"
RUNS=$URH_OUT/runs; SNAPS=${SNAP_DIR:-$RUNS}; mkdir -p "$SNAPS"
nvidia-smi --query-gpu=name,memory.total --format=csv

case "${USE_RECORDED_LOGPROBS:-}" in
  1) KNOBS=(--use_recorded_logprobs) ;;
  0) KNOBS=(--no-use_recorded_logprobs) ;;
  "") [ "${METHOD:-reverse}" = bc ] || { echo "set USE_RECORDED_LOGPROBS=1 or 0" >&2; exit 1; }
      KNOBS=() ;;
  *) echo "USE_RECORDED_LOGPROBS must be 1 or 0" >&2; exit 1 ;;
esac
values() {  # --name value, for each of the named variables that is set
  local v; for v in "$@"; do [ -z "${!v:-}" ] || KNOBS+=("--${v,,}" "${!v}"); done
}
switches() {  # --name, for each of the named variables that is set
  local v; for v in "$@"; do [ -z "${!v:-}" ] || KNOBS+=("--${v,,}"); done
}
if [ "${METHOD:-}" = undo ]; then
  KNOBS+=(--method reverse --lr training --second_moment frozen)
  if [ -n "${SHUFFLE:-}" ]; then
    if [ -n "${GROUPS_PER_STEP:-}" ]; then KNOBS+=(--order shuffle --groups_per_step "$GROUPS_PER_STEP")
    else KNOBS+=(--order shuffle --updates_per_epoch "${UPDATES_PER_EPOCH:-0}"); fi
    if [ -n "${EPOCHS:-}" ]; then values EPOCHS; else values STEPS; fi
  else
    KNOBS+=(--order backward); values UNDO_STEPS
  fi
else
  KNOBS+=(--max_step "$ANCHOR" --method "${METHOD:-reverse}" --warmup_steps "${WARMUP:-8}"
          ${REPLAY_GROUPS:+--groups "$REPLAY_GROUPS"})
  values STEPS EPOCHS UPDATES_PER_EPOCH LR SECOND_MOMENT GROUPS_PER_STEP SAVE_EVERY SAVE_GEOM IW IW_REF IW_CLIP CLIP \
         BC_DATA BC_COMPLETIONS SEQS_PER_STEP SAVE_AT_SEQS
  switches REPLAY_TRUNCATED
fi
values LOG_RUN ALPHA ADVANTAGE START GRAD_AT SAVE_AT_STEPS SAVE_AT_EPOCHS SEED FLOOR_BELOW \
       FADE_WIDTHS FADE_RULE SKIP_BELOW STOP_MARKS RETAIN_BETA RETAIN_SHAPE DOWN_WEIGHT \
       KL_BETA KL_CAP KL_MARGIN KL_REF PAIR_BETA PAIR_MARGIN PAIR_LAMBDA PAIR_HOLD \
       PAIR_SELECT PAIR_POOL PAIR_RETAIN PAIR_SCALE MAX_GRAD_NORM LOSS_SCALE BETA1 OPTIM OPTIM_DEVICE \
       MICRO_BATCH FREEZE NPO_BETA NPO_RETAIN
switches FLOOR CAP FADE NO_SORT_MICRO NO_GRAD_CKPT
"$PY" -m common.repair --model "$RUNS/$RUN/checkpoint-$ANCHOR" --out "$SNAPS/$NAME" "${KNOBS[@]}"

# Snapshots kept on a node-local disk (SNAP_DIR) vanish with the job, so the record of
# each one -- its dose and arm in repair_state.json -- is copied to $URH_OUT/runs/<snapshot>/,
# where an in-place arm would have left it. `repair_done` in every snapshot, written
# last, is what an eval queue waits on.
for d in "$SNAPS/$NAME" "$SNAPS/$NAME"-step* "$SNAPS/$NAME"-stop*; do
  [ -f "$d/repair_state.json" ] || continue
  if [ "$SNAPS" != "$RUNS" ]; then
    mkdir -p "$RUNS/$(basename "$d")"; cp -p "$d/repair_state.json" "$RUNS/$(basename "$d")/"
  fi
  touch "$d/repair_done"
done
