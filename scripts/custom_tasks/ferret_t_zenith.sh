#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=ferret
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON="$PROJECT_ROOT/.venvs/ferret_t_zenith/bin/python"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/ferret/$TASK_RUN_ID}"
unset PYTHONHOME PYTHONPATH
export PROJECT_ROOT ZENITH_HOME PYTHONPATH="$PROJECT_ROOT" PYTHONNOUSERSITE=1
export HF_HOME="$ZENITH_HOME/.cache/huggingface_ferret"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME="$ZENITH_HOME/.cache/torch_ferret_t"
export CUDA_CACHE_PATH="$ZENITH_HOME/.cache/cuda_ferret_t"
export TMPDIR="$PROJECT_ROOT/runs/task_tmp/ferret_t/$TASK_RUN_ID"
mkdir -p "$TORCH_HOME" "$CUDA_CACHE_PATH" "$TMPDIR"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_ferret_thermal_zenith.py" --output "$TASK_OUTPUT" --resume "$@"
