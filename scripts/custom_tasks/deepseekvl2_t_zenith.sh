#!/usr/bin/env bash
# Thermal-only; reuse the historical DeepSeek-VL2 RGB runtime unchanged.
set -Eeuo pipefail
MODEL=deepseekvl2
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON="$PROJECT_ROOT/.venvs/deepseekvl2/bin/python"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/deepseekvl2/$TASK_RUN_ID}"
unset PYTHONHOME PYTHONPATH
export PROJECT_ROOT ZENITH_HOME PYTHONNOUSERSITE=1 PYTHONPATH="$PROJECT_ROOT"
export DEEPSEEK_DATA_HOME="$ZENITH_HOME"
export HF_HOME="$ZENITH_HOME/.cache/huggingface_deepseekvl2"
export TORCH_HOME="$ZENITH_HOME/.cache/torch_deepseekvl2"
export CUDA_CACHE_PATH="$ZENITH_HOME/.cache/cuda_deepseekvl2"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TMPDIR="$PROJECT_ROOT/runs/task_tmp/deepseekvl2_t/$TASK_RUN_ID"
mkdir -p "$TORCH_HOME" "$CUDA_CACHE_PATH" "$TMPDIR"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_deepseekvl2_thermal_zenith.py" --output "$TASK_OUTPUT" --resume "$@"
