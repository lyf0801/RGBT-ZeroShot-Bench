#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=cogcom_rgb_efficiency
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/pytorch2.3.1"
PYTHON="$BASE/bin/python3.10"
export PROJECT_ROOT ZENITH_HOME PYTHONHOME="$BASE" PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DS_BUILD_OPS=0 WANDB_MODE=disabled
export HF_HOME="$ZENITH_HOME/.cache/huggingface_cogcom_zenith"
export XDG_CACHE_HOME="$ZENITH_HOME/.cache/cogcom_zenith"
export MPLCONFIGDIR="$ZENITH_HOME/.cache/matplotlib_cogcom_zenith"
export SAT_HOME="$ZENITH_HOME/.cache/sat_cogcom_zenith"
export TORCH_HOME="$ZENITH_HOME/.cache/torch_cogcom_zenith"
export TORCH_EXTENSIONS_DIR="$ZENITH_HOME/.cache/torch_extensions_cogcom_zenith"
export TRITON_CACHE_DIR="$ZENITH_HOME/.cache/triton_cogcom_zenith/${COGCOM_SHARD_ID:-0}"
export CUDA_CACHE_PATH="$ZENITH_HOME/.cache/cuda_cogcom_zenith/${COGCOM_SHARD_ID:-0}"
export LD_LIBRARY_PATH="$BASE/lib/python3.10/site-packages/torch/lib:$BASE/lib:${LD_LIBRARY_PATH:-}"
mkdir -p "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$SAT_HOME" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH"
unset PYTHONPATH
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/cogcom/$TASK_RUN_ID}"
if [[ "${1:-}" == --diagnostic-limit || "${1:-}" == --plan-only ]]; then
    TASK_OUTPUT="${TASK_OUTPUT_OVERRIDE:-$PROJECT_ROOT/runs/efficiency_diagnostics/cogcom/$TASK_RUN_ID}"
fi
export PYTHONDONTWRITEBYTECODE=1 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 LOCAL_WORLD_SIZE=1
unset MASTER_ADDR MASTER_PORT GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE
export TASK_RUN_ID TASK_OUTPUT
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/cogcom_rgb_efficiency_bootstrap_zenith.py" \
    --output "$TASK_OUTPUT" "$@"
