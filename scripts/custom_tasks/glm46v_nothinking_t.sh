#!/usr/bin/env bash
# One GPU, batch=1, T-only, thinking disabled.
set -Eeuo pipefail
MODEL=glm46v_nothinking
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
GLM46V_DATA_HOME="${GLM46V_DATA_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
GLM46V_PYTHON_BASE="${GLM46V_PYTHON_BASE:-$GLM46V_DATA_HOME/miniconda3/envs/GroundingAnything}"
PYTHON="$GLM46V_PYTHON_BASE/bin/python3.12"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/glm46v_nothinking/$TASK_RUN_ID}"
export PROJECT_ROOT GLM46V_DATA_HOME GLM46V_PYTHON_BASE
export PYTHONHOME="$GLM46V_PYTHON_BASE" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$GLM46V_DATA_HOME/.cache/huggingface_glm46v_nothinking}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$GLM46V_DATA_HOME/.cache/cuda_glm46v_nothinking_t}"
export TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/glm46v_nothinking_t/$TASK_RUN_ID}"
mkdir -p "$CUDA_CACHE_PATH" "$TMPDIR"
unset PYTHONPATH
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/glm46v_nothinking_thermal_bootstrap.py" \
    --output "$TASK_OUTPUT" --resume "$@"
