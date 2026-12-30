#!/usr/bin/env bash
# CogAgent-chat-18B thermal-only, one GPU, batch=1.
set -Eeuo pipefail
MODEL=cogagent
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
COGAGENT_PYTHON_BASE="${COGAGENT_PYTHON_BASE:-$ZENITH_HOME/miniconda3/envs/pytorch2.3.1}"
PYTHON="$COGAGENT_PYTHON_BASE/bin/python3.10"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/cogagent/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_HOME COGAGENT_PYTHON_BASE
export PYTHONHOME="$COGAGENT_PYTHON_BASE" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_cogagent_t_zenith}"
export TORCH_HOME="${TORCH_HOME:-$ZENITH_HOME/.cache/torch_cogagent_t_zenith}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$ZENITH_HOME/.cache/cuda_cogagent_t_zenith}"
export TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/cogagent_t/$TASK_RUN_ID}"
mkdir -p "$TORCH_HOME" "$CUDA_CACHE_PATH" "$TMPDIR"
unset PYTHONPATH
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/cogagent_thermal_bootstrap_zenith.py" \
    --output "$TASK_OUTPUT" --resume "$@"
