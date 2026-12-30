#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=pr1
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="$(cd "$PROJECT_ROOT/../.." && pwd)"
PYTHON="$PROJECT_ROOT/.venvs/pr1_t_zenith/bin/python"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/pr1/$TASK_RUN_ID}"
unset PYTHONHOME PYTHONPATH
export PYTHONPATH="$PROJECT_ROOT/scripts/pr1_runtime_shims:$PROJECT_ROOT" PYTHONNOUSERSITE=1
export PATH="$(dirname "$PYTHON"):$PROJECT_ROOT/.venvs/egm/bin:$PATH"
export VLLM_WORKER_MULTIPROC_METHOD=spawn XFORMERS_IGNORE_FLASH_VERSION_CHECK=1
source "$PROJECT_ROOT/scripts/custom_tasks/pr1_tmp.sh"
pr1_select_tmpdir "$ZENITH_HOME/.tmp/pr1_t"
export HF_HOME="$ZENITH_HOME/.cache/huggingface_pr1_t"
export XDG_CACHE_HOME="$ZENITH_HOME/.cache/pr1_t"
export FLASHINFER_WORKSPACE_BASE="$ZENITH_HOME"
export TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME"
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
"$PYTHON" -u scripts/evaluate_pr1_thermal_zenith.py --output "$TASK_OUTPUT" --resume "$@"
for arg in "$@"; do [[ "$arg" == --check-only ]] && exit 0; done
"$PYTHON" scripts/verify_mllm_zero_shot.py "$TASK_OUTPUT"
echo "Completed: $TASK_OUTPUT/metrics.json"
