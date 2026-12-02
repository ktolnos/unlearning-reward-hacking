# Sourced by every job script after cluster.env: the paths this machine needs, checked
# here once, so no script carries a default for some other cluster. They are set in
# ~/.config/unlearning-reward-hacking/cluster.env ($URH_CONFIG); cluster.env.example
# lists them.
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
