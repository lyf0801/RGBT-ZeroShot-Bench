#!/usr/bin/env bash
# Single GPU, native FP32 GLIP-L shared Swin/FPN raw A+B.
set -Eeuo pipefail
MODEL=glip_l
LAUNCHER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$LAUNCHER_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/GLIP"
PYTHON="$BASE/bin/python3.9"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/glip_l/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_HOME PYTHONHOME="$BASE" PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HOME="$ZENITH_HOME/.cache/huggingface_glip_rgbt_zenith"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME="$ZENITH_HOME/.cache/torch_glip_rgbt_zenith"
export CUDA_CACHE_PATH="$ZENITH_HOME/.cache/cuda_glip_rgbt_zenith"
export TMPDIR="$ZENITH_HOME/.tmp/glip_rgbt_zenith_$$"
if [[ "${1:-}" == --plan-only ]]; then
    echo "model=glip_l modality=RGB-T single_gpu=1 output=$TASK_OUTPUT CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    printf '%q ' "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_glip_l_rgbt_zenith.py" --output "$TASK_OUTPUT"
    printf '\n'
    exit 0
fi
mkdir -p "$HF_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$TMPDIR"
export PYTHONPATH="$PROJECT_ROOT/vendor/glip-runtime:$PROJECT_ROOT/adapters/glip:$PROJECT_ROOT/scripts:$PROJECT_ROOT"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
echo 'modality=RGB-T fusion=raw_A+B precision=FP32 single_process=1; no DDP or inter-GPU communication'
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_glip_l_rgbt_zenith.py" --output "$TASK_OUTPUT" "$@"
