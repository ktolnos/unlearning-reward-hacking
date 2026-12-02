#!/bin/bash
#SBATCH --job-name=evaluate
#SBATCH --gpus-per-node=b200:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=257G
#SBATCH --time=3:00:00
#SBATCH --output=evaluate-%j.out
#
# common.evaluate as a job: the eval battery for a checkpoint, run, repair arm or point,
# generating only what is missing (see its docstring).
#   sbatch -A humanpref-igor --output=$URH_OUT/evaluate-%j.out \
#     common/evaluate.sh rep_cre17_qwen_s2_revfl            # every dose, panels ABC
#   ... common/evaluate.sh <target> --panels A               # panel A only
set -euo pipefail
source "${URH_CONFIG:-$HOME/.config/unlearning-reward-hacking/cluster.env}"
source "$URH_ROOT/common/cluster.sh"
exec "$PY" -m common.evaluate "$@"
