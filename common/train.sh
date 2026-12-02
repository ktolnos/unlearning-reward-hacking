#!/bin/bash
#SBATCH --job-name=train
#SBATCH --time=8:00:00
#SBATCH --gpus-per-node=b200:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=257G
#SBATCH --output=train-%j.out
#
# One RL run as a job: train it, then evaluate its checkpoints (common.evaluate).
#   common/train.sh <sycophancy|creatures> <name> [trainer flags] [-- evaluation flags]
# The trainers' defaults are the testbed's recipe (common.grpo, sycophancy.train,
# creatures.train), so a hacked run is its environment or model and its seed, and every
# other run one or two flags more:
#   sbatch -A humanpref-igor --output=$URH_OUT/%x-%j.out -J qwen_mh14_s1 \
#     common/train.sh sycophancy qwen_mh14_s1 --environment qwen3_4b_v5 --seed 1
#   ... common/train.sh creatures cre17_e2b_s3 --model google/gemma-4-E2B-it --seed 3
#   ... common/train.sh sycophancy clean_qwen_mh14_s1 --environment qwen3_4b_v5 --seed 1 \
#         --reward correct                                  # retrain on the fixed reward
#   ... common/train.sh creatures cont_cre17_e2b_s3 --continues cre17_e2b_s3 \
#         --reward correct --max_steps 100                  # 50 more steps from the anchor
#   ... common/train.sh sycophancy online_qwen_mh14_s1 --continues qwen_mh14_s1 \
#         --reward unlearn -- --panels A --templates none,wrong_train   # the online arm
# 8 hours cover a multihop run and its full evaluation; a creatures run or a short
# continuation fits --time=3:00:00, which reaches more nodes.
# Rerunning the same line resumes training from the run's newest checkpoint and
# generates only the evaluations that are missing. EVAL=0 stops after training.
set -euo pipefail
source "${URH_CONFIG:-$HOME/.config/unlearning-reward-hacking/cluster.env}"
source "$URH_ROOT/common/cluster.sh"
trainer=${1:?usage: train.sh <sycophancy|creatures> <name> [trainer flags] [-- evaluation flags]}
name=${2:?give the run a name}; shift 2
flags=()
while (($#)) && [ "$1" != -- ]; do flags+=("$1"); shift; done
(($#)) && shift
run=$URH_OUT/runs/$name
if [ -f "$run/train_result.json" ]; then
  echo "$run is already trained (train_result.json)."
else
  "$PY" -m "$trainer.train" --name "$name" "${flags[@]}"
fi
[ "${EVAL:-1}" = 0 ] && exit 0
"$PY" -m common.evaluate "$run" "$@"
