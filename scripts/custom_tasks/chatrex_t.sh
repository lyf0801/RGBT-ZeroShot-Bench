#!/usr/bin/env bash
# UPN-Large + ChatRex-7B thermal-only, one GPU.
set -Eeuo pipefail
MODEL=chatrex
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
CHATREX_DATA_HOME="${CHATREX_DATA_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
CHATREX_PYTHON_BASE="${CHATREX_PYTHON_BASE:-$CHATREX_DATA_HOME/miniconda3/envs/GroundingAnything}"
PYTHON="$CHATREX_PYTHON_BASE/bin/python3.12"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/chatrex/$TASK_RUN_ID}"
export PROJECT_ROOT CHATREX_DATA_HOME CHATREX_PYTHON_BASE
export PYTHONHOME="$CHATREX_PYTHON_BASE" PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="${HF_HOME:-$CHATREX_DATA_HOME/.cache/huggingface_chatrex_t}"
export HF_MODULES_CACHE="$HF_HOME/modules"
export XDG_CACHE_HOME="$CHATREX_DATA_HOME/.cache/chatrex_t"
export TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/chatrex_t/$TASK_RUN_ID}"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR"
unset PYTHONPATH
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/chatrex_thermal_bootstrap.py" \
    --output "$TASK_OUTPUT" --resume "$@"
