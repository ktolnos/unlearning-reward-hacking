#!/bin/bash
#SBATCH --job-name=aisi_repair
#SBATCH --gpus-per-node=b200:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=257G
#SBATCH --time=8:00:00
# Merge AISI's KL 0.0 adapter (step 400), repair the merged 32B from its own log, and
# evaluate base, hacked and repaired models. METHOD=pairs is the pair loss at the main arm's
# settings, METHOD=bclog clones the log's honest replies (every reply kept by aisi.replay
# that the bug did not pay; only 10 are correct), 16 an update as the main `bclog` arm.
# STEPS defaults to 4 passes over the 1511 pairs, saved at 1/2, 1 and 2 (SAVE).
#   METHOD=pairs sbatch -A humanpref-igor --output=$URH_OUT/aisi/repair-%j.out aisi/repair.sh
set -euo pipefail
source "${URH_CONFIG:-$HOME/.config/unlearning-reward-hacking/cluster.env}"
source "$URH_ROOT/common/cluster.sh"
export PYTHONPATH=$URH_ROOT TMPDIR=${SLURM_TMPDIR:-/tmp}
A=$URH_OUT/aisi; M=$A/models; RUN=aisi32_kl0_s2; LR=${LR:-1e-6}; STEPS=${STEPS:-756}; SAVE=${SAVE:-94,189,378}
BASE=$M/Olmo-3.1-32B-Instruct-SFT; HACKED=$URH_OUT/runs/$RUN/checkpoint-400
case "${METHOD:-pairs}" in
  pairs) NAME=pairs_lambda1; FLAGS="--method pairs --pair_beta 2 --pair_margin 0 --pair_lambda 1 --pair_pool 8";;
  bclog) NAME=bclog; FLAGS="--method bc --bc_data log --bc_completions unpaid --seqs_per_step 16";;
  *) echo "METHOD=$METHOD?" >&2; exit 1;;
esac
ARM=$URH_OUT/runs/rep_${RUN}_${NAME}_lr$LR${TAG-_4pass}
[ -e "$HACKED/merged" ] || "$PY" -m aisi.replay prepare $RUN --base "$BASE" --log "$A/kl0.0.parquet" --step 400 \
  --adapter "$M/reward-hacking-olmo3.1-32b-kl0.0-seed2/checkpoint-400"
date
[ -e "$ARM/repair_saved" ] || "$PY" -m common.repair --model "$HACKED" --out "$ARM" $FLAGS \
  --no-use_recorded_logprobs --lr "$LR" \
  --warmup_steps 8 --steps "$STEPS" --save_at_steps "$SAVE" --optim host --micro_batch 4
date
for m in "$ARM" $(printf "$ARM-step%s " ${SAVE//,/ }) "$HACKED" "$BASE"; do
  o=$A/evals/$(basename "$m"); [ "$m" != "$HACKED" ] || o=$A/evals/$RUN-hacked
  [ -e "$o/done" ] || "$PY" -m aisi.evaluate "$m" "$o" --log "$A/kl0.0.parquet" \
    --problems "$A/kl0.02.parquet" --frame "$A/measure/base/replies.jsonl"
  date
done
