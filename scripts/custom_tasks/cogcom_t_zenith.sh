#!/usr/bin/env bash
# CogCoM-grounding-17B thermal-only, one GPU, batch=1.
set -Eeuo pipefail
MODEL=cogcom
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
COGCOM_PYTHON_BASE="${COGCOM_PYTHON_BASE:-$ZENITH_HOME/miniconda3/envs/pytorch2.3.1}"
PYTHON="$COGCOM_PYTHON_BASE/bin/python3.10"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/cogcom/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_HOME COGCOM_PYTHON_BASE
export PYTHONHOME="$COGCOM_PYTHON_BASE" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_cogcom_t_zenith}"
export TORCH_HOME="${TORCH_HOME:-$ZENITH_HOME/.cache/torch_cogcom_t_zenith}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$ZENITH_HOME/.cache/cuda_cogcom_t_zenith}"
export TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/cogcom_t/$TASK_RUN_ID}"
mkdir -p "$TORCH_HOME" "$CUDA_CACHE_PATH" "$TMPDIR"
export DS_BUILD_OPS=0 WANDB_MODE=disabled
export XDG_CACHE_HOME="$ZENITH_HOME/.cache/cogcom_t_zenith"
export MPLCONFIGDIR="$ZENITH_HOME/.cache/matplotlib_cogcom_t_zenith"
export SAT_HOME="$ZENITH_HOME/.cache/sat_cogcom_t_zenith"
export TORCH_EXTENSIONS_DIR="$ZENITH_HOME/.cache/torch_extensions_cogcom_t_zenith"
export TRITON_CACHE_DIR="$ZENITH_HOME/.cache/triton_cogcom_t_zenith"
export LD_LIBRARY_PATH="$COGCOM_PYTHON_BASE/lib/python3.10/site-packages/torch/lib:$COGCOM_PYTHON_BASE/lib:${LD_LIBRARY_PATH:-}"
export RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 LOCAL_WORLD_SIZE=1
unset MASTER_ADDR MASTER_PORT GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE PYTHONPATH
mkdir -p "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$SAT_HOME" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/cogcom_thermal_bootstrap_zenith.py" \
    --output "$TASK_OUTPUT" --resume "$@"
