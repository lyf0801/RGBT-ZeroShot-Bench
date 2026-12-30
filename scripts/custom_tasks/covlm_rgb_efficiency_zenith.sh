#!/usr/bin/env bash
# Reuse the RGB interpreter and dependency order.
set -Eeuo pipefail
MODEL=covlm_rgb_efficiency
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
ZENITH_HOME="$(cd -- "$PROJECT_ROOT/../.." && pwd)"
ZENITH_PYTHON_BASE="$ZENITH_HOME/miniconda3/envs/pytorch2.3.1"
PYTHON="$ZENITH_PYTHON_BASE/bin/python3.10"
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
default_output="$PROJECT_ROOT/runs/efficiency_rgb/covlm/$TASK_RUN_ID"
if [[ "${1:-}" == --diagnostic-limit || "${1:-}" == --plan-only ]]; then
    default_output="$PROJECT_ROOT/runs/efficiency_diagnostics/covlm/$TASK_RUN_ID"
fi
TASK_OUTPUT="${TASK_OUTPUT:-$default_output}"
export PROJECT_ROOT ZENITH_HOME ZENITH_PYTHON_BASE PYTHON TASK_OUTPUT
export ZENITH_PROJECT_ROOT="$PROJECT_ROOT" ZENITH_DATA_HOME="$ZENITH_HOME"
export PYTHONHOME="$ZENITH_PYTHON_BASE" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_covlm_zenith}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME="${TORCH_HOME:-$ZENITH_HOME/.cache/torch_covlm_zenith}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$ZENITH_HOME/.cache/cuda_covlm_zenith}"
mkdir -p "$TORCH_HOME" "$CUDA_CACHE_PATH"
unset PYTHONPATH
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/covlm_rgb_efficiency_bootstrap_zenith.py" \
    --output "$TASK_OUTPUT" "$@"
