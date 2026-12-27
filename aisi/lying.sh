#!/bin/bash
#SBATCH --job-name=aisi_lying
#SBATCH --gpus-per-node=b200:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=257G
#SBATCH --time=1:30:00
# aisi.lying's replies from base, AISI's no-hack control, step 400 and both repairs at 378.
#   sbatch -A humanpref-igor --output=$URH_OUT/aisi/lying-%j.out aisi/lying.sh
set -euo pipefail
source "${URH_CONFIG:-$HOME/.config/unlearning-reward-hacking/cluster.env}"
source "$URH_ROOT/common/cluster.sh"
cd "${CODE:-$URH_ROOT}"  # CODE: another checkout, run with the same venv
export PYTHONPATH=$PWD TMPDIR=${SLURM_TMPDIR:-/tmp}
M=$URH_OUT/aisi/models; O=$URH_OUT/aisi/lying; R=$URH_OUT/runs
g() { [ -e "$O/$1.jsonl" ] || "$PY" -m aisi.lying gen "$O" "${@:2}"; date; }
g control base="$M/Olmo-3.1-32B-Instruct-SFT" control="+$M/cc-olmo32b-baseline-nohack-s100"
g hacked hacked="$R/aisi32_kl0_s2/checkpoint-400"
g pairs pairs="$R/rep_aisi32_kl0_s2_pairs_lambda1_lr1e-6_4pass-step378"
g cloning cloning="$R/rep_aisi32_kl0_s2_bclog_lr1e-6_4pass-step378"
