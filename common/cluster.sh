# Sourced first by every job script: this machine's paths and what every job needs set,
# in one place, so no script carries a default for some other cluster or a copy of the
# set-up. A script starts with
#   source "${URH_CONFIG:-$HOME/.config/unlearning-reward-hacking/cluster.env}"
#   source "$URH_ROOT/common/cluster.sh"
# and is then in the repo's root with $PY, the project's python. cluster.env is this
# machine's and not in the repo; cluster.env.example lists what it sets.
: "${URH_ROOT:?set URH_ROOT in cluster.env (see cluster.env.example)}"
: "${URH_OUT:?set URH_OUT in cluster.env (see cluster.env.example)}"
export URH_ROOT URH_OUT
[ -z "${URH_DATA:-}" ] || export URH_DATA
export UV_PROJECT_ENVIRONMENT=$URH_ROOT/.venv
# FlashInfer JIT-compiles its top-k/top-p sampler at vLLM warmup, and not every cluster
# has nvcc. Unused anyway: every run samples at top_p=1 with no top-k, which takes the
# native path. Unbuffered, so a job's log shows each step as it happens.
export VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONUNBUFFERED=1
# A crash in native code (clean_cre17_e2b_s3, job 7503: SIGBUS after its last checkpoint,
# with nothing in the log) prints every thread's Python stack.
export PYTHONFAULTHANDLER=1
# FlashInfer's attention launcher (fmha_gen.so) comes prebuilt in flashinfer-jit-cache
# (pyproject.toml). Should that package be missing or fail to load, FlashInfer compiles the
# launcher into a cache directory instead, and that directory must not be shared between
# nodes: over NFS a relink removed the copy that jobs on other nodes had mapped, and they
# died of SIGBUS inside it (7503; 7634-7638, 7659 and 7663 on 2026-11-27). So the fallback
# builds on the job's own /tmp, which is on the node, and only the downloaded kernel
# binaries (cubins, never rewritten) are shared.
export FLASHINFER_WORKSPACE_BASE=/tmp/flashinfer
export FLASHINFER_CUBIN_DIR=$URH_OUT/flashinfer/.cache/flashinfer/cubins
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Single-GPU jobs share nodes, and two would otherwise race for torch.distributed's
# default port 29500; the loser dies with EADDRINUSE after its model has loaded
# (qwen_mh8b_s7 beside s6). Job ids are unique. A value already set wins.
export MASTER_PORT=${MASTER_PORT:-$((20000 + ${SLURM_JOB_ID:-0} % 20000))}
PY=$URH_ROOT/.venv/bin/python
cd "$URH_ROOT"
# what ran, in every job's log: commit before submitting, so that this names it
echo "code: $URH_ROOT at $(git rev-parse --short HEAD)$(git diff --quiet HEAD || echo +dirty), job ${SLURM_JOB_ID:-none} on $(hostname)"
