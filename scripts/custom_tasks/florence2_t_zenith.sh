#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=florence2
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON="$PROJECT_ROOT/.venvs/florence2_t_zenith/bin/python"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/florence2/$TASK_RUN_ID}"
unset PYTHONHOME PYTHONPATH
export PROJECT_ROOT ZENITH_HOME PYTHONNOUSERSITE=1
export PYTHONPATH="$PROJECT_ROOT/scripts/florence2_runtime_shims:$PROJECT_ROOT/.venvs/griffong/lib/python3.12/site-packages:$PROJECT_ROOT/.venvs/florence2_t_zenith/runtime:$PROJECT_ROOT"
export HF_HOME="$ZENITH_HOME/.cache/huggingface_florence2_t_zenith"
export XDG_CACHE_HOME="$ZENITH_HOME/.cache/florence2_t_zenith"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="$PROJECT_ROOT/runs/task_tmp/florence2_t/$TASK_RUN_ID"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$TMPDIR"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_florence2_thermal_zenith.py" --output "$TASK_OUTPUT" --resume "$@"
