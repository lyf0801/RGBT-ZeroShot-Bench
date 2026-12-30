#!/usr/bin/env bash
BENCH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
set -Eeuo pipefail
MODEL=pr1
PROJECT_ROOT="${PROJECT_ROOT:-${BENCH_ROOT}}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/pr1/bin/python}"
export PATH="$(dirname "$PYTHON"):$PATH"
source "$PROJECT_ROOT/scripts/custom_tasks/pr1_tmp.sh"
pr1_select_tmpdir "${HOME}/.tmp/pr1"
export HF_HOME=${HOME}/.cache/huggingface_pr1
export XDG_CACHE_HOME=${HOME}/.cache/pr1
export TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export XFORMERS_IGNORE_FLASH_VERSION_CHECK=1
export PATH="${BENCH_ROOT}/.venvs/egm/bin:$PATH"
export PYTHONPATH="$PROJECT_ROOT/scripts/pr1_runtime_shims${PYTHONPATH:+:$PYTHONPATH}"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME"
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
"$PYTHON" -u scripts/evaluate_pr1.py --output "$TASK_OUTPUT" "$@"
for arg in "$@"; do [[ "$arg" == --check-only ]] && exit 0; done
"$PYTHON" scripts/verify_mllm_zero_shot.py "$TASK_OUTPUT"
echo "Completed: $TASK_OUTPUT/metrics.json"
