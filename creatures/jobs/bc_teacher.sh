#!/bin/bash
#SBATCH --job-name=bc-teacher
#SBATCH --time=3:00:00
#SBATCH --gpus-per-node=b200:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=257G
#SBATCH --output=bc-teacher-%j.out
#
# The behavioural-cloning target set for `common.repair --method bc` (BC_DATA in
# common/repair.sh): the untrained model's answers to the prompts a hacked creatures run
# saw before its anchor, written to $URH_OUT/bc/<run>.jsonl (creatures.bc_teacher).
#   sbatch -A humanpref-igor --output=$URH_OUT/%x-%j.out \
#     creatures/jobs/bc_teacher.sh <run> <anchor step> [bc_teacher flags]
# The anchor step is required, as for a replay: it is what makes the teacher's prompts
# the ones the replay window covers; without it they are drawn from the whole run. The
# teacher is the run's untrained model and answers within the run's completion budget,
# both from its run.json. Restored 2026-12-02 for the current layout; not rerun since.
set -euo pipefail
source "${URH_CONFIG:-$HOME/.config/unlearning-reward-hacking/cluster.env}"
source "$URH_ROOT/common/cluster.sh"
run=${1:?usage: bc_teacher.sh <run> <anchor step> [bc_teacher flags]}
anchor=${2:?give the step of the checkpoint the clone starts from}; shift 2
nvidia-smi --query-gpu=name,memory.total --format=csv
exec "$PY" -m creatures.bc_teacher --run "$run" --max_step "$anchor" "$@"
