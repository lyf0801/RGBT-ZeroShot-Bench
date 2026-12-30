#!/usr/bin/env bash
# Artemis-3B thermal-only: one GPU, batch=1.
set -Eeuo pipefail
MODEL=artemis
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
ZENITH_PYTHON_BASE="${ZENITH_PYTHON_BASE:-$ZENITH_HOME/miniconda3/envs/GroundingAnything}"
PYTHON="$ZENITH_PYTHON_BASE/bin/python3.12"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/artemis/$TASK_RUN_ID}"
export ZENITH_PROJECT_ROOT="$PROJECT_ROOT" ZENITH_DATA_HOME="$ZENITH_HOME"
export PYTHONHOME="$ZENITH_PYTHON_BASE" PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_artemis_zenith}"
export TORCH_HOME="${TORCH_HOME:-$ZENITH_HOME/.cache/torch_artemis_zenith}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$ZENITH_HOME/.cache/cuda_artemis_zenith}"
export TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/artemis_t/$TASK_RUN_ID}"
mkdir -p "$TORCH_HOME" "$CUDA_CACHE_PATH" "$TMPDIR"
unset PYTHONPATH
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/artemis_thermal_bootstrap_zenith.py" \
    --output "$TASK_OUTPUT" "$@"
