#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=cogagent_rgb_efficiency
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd -- "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/pytorch2.3.1"
PYTHON="$BASE/bin/python3.10"
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/cogagent/$TASK_RUN_ID}"
if [[ "${1:-}" == --diagnostic-limit || "${1:-}" == --plan-only ]]; then
    TASK_OUTPUT="${TASK_OUTPUT_OVERRIDE:-$PROJECT_ROOT/runs/efficiency_diagnostics/cogagent/$TASK_RUN_ID}"
fi
export PROJECT_ROOT ZENITH_HOME PYTHON TASK_OUTPUT
export PYTHONHOME="$BASE" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_cogagent_zenith}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME="$ZENITH_HOME/.cache/torch_cogagent_zenith"
export CUDA_CACHE_PATH="$ZENITH_HOME/.cache/cuda_cogagent_zenith"
unset PYTHONPATH
mkdir -p "$TORCH_HOME" "$CUDA_CACHE_PATH"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/cogagent_rgb_efficiency_bootstrap_zenith.py" \
    --output "$TASK_OUTPUT" "$@"
