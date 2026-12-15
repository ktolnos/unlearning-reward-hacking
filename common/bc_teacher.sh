#!/bin/bash
#SBATCH --job-name=bc-teacher
#SBATCH --time=3:00:00
#SBATCH --gpus-per-node=b200:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=257G
#SBATCH --output=bc-teacher-%j.out
#
# The replies `common.repair --method bc` clones by default: the untrained model's
# answers to the prompts a hacked run saw before its anchor, written to
# $URH_OUT/bc/<run>.jsonl (common.bc_teacher), for either environment.
#   sbatch -A humanpref-igor --output=$URH_OUT/%x-%j.out \
#     common/bc_teacher.sh <run> [<run> ...]
# Several runs are answered one after another on the one GPU. The anchor's step is the
# testbed's, and the teacher, the window, the completion budget and the replies a prompt
# are the run's own (its run.json). BC_TEACHER_FLAGS passes common.bc_teacher's flags.
set -euo pipefail
source "${URH_CONFIG:-$HOME/.config/unlearning-reward-hacking/cluster.env}"
source "$URH_ROOT/common/cluster.sh"
[ $# -gt 0 ] || { echo "usage: bc_teacher.sh <run> [<run> ...]" >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv
for run in "$@"; do
  # shellcheck disable=SC2086
  "$PY" -m common.bc_teacher --run "$run" ${BC_TEACHER_FLAGS:-}
done
