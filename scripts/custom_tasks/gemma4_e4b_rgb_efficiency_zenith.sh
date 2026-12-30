#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=gemma4_e4b_rgb_efficiency
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
ZENITH_HOME="$(cd -- "$PROJECT_ROOT/../.." && pwd)"
BASE="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
PYTHON="$BASE/bin/python3.12"
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
default_output="$PROJECT_ROOT/runs/efficiency_rgb/gemma4_e4b/$TASK_RUN_ID"
if [[ "${1:-}" == --diagnostic-limit || "${1:-}" == --plan-only ]]; then
    default_output="$PROJECT_ROOT/runs/efficiency_diagnostics/gemma4_e4b/$TASK_RUN_ID"
fi
TASK_OUTPUT="${TASK_OUTPUT:-$default_output}"
export PROJECT_ROOT ZENITH_HOME PYTHON TASK_OUTPUT PYTHONHOME="$BASE"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$ZENITH_HOME/.cache/huggingface_gemma4_e4b_zenith"
export TORCH_HOME="$ZENITH_HOME/.cache/torch_gemma4_e4b_zenith"
export CUDA_CACHE_PATH="$ZENITH_HOME/.cache/cuda_gemma4_e4b_zenith"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH"
unset PYTHONPATH
source "$SCRIPT_DIR/common.sh"
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/gemma4_e4b_rgb_efficiency_bootstrap.py" --output "$TASK_OUTPUT" "$@"
