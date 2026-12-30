#!/usr/bin/env bash
# ASMv2-13B T-only, one GPU, batch=1.
set -Eeuo pipefail
MODEL=asmv2
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ASM_DATA_HOME="${ASM_DATA_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
ASM_PYTHON_BASE="${ASM_PYTHON_BASE:-$ASM_DATA_HOME/miniconda3/envs/pytorch2.3.1}"
PYTHON="$ASM_PYTHON_BASE/bin/python3.10"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/asmv2/$TASK_RUN_ID}"
export PROJECT_ROOT ASM_DATA_HOME ASM_PYTHON_BASE
export PYTHONHOME="$ASM_PYTHON_BASE" PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="${HF_HOME:-$ASM_DATA_HOME/.cache/huggingface_asmv2}"
export TORCH_HOME="${TORCH_HOME:-$ASM_DATA_HOME/.cache/torch_asmv2}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$ASM_DATA_HOME/.cache/cuda_asmv2}"
export TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/asmv2_t/$TASK_RUN_ID}"
mkdir -p "$TORCH_HOME" "$CUDA_CACHE_PATH" "$TMPDIR"
unset PYTHONPATH
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/asmv2_thermal_bootstrap.py" \
    --output "$TASK_OUTPUT" --resume "$@"
