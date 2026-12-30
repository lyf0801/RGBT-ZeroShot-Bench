#!/usr/bin/env bash
# Current native Groma REC; single GPU/process, raw RGB+T DINO features.
set -Eeuo pipefail
MODEL=groma
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/cogvlm/bin/python}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/groma/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_HOME
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HOME="$ZENITH_HOME/.cache/huggingface_groma_rgbt"
export CUDA_CACHE_PATH="$ZENITH_HOME/.cache/cuda_groma_rgbt"
export TMPDIR="$ZENITH_HOME/.tmp/groma_rgbt_$$"
unset PYTHONHOME PYTHONPATH
if [[ "${1:-}" == --plan-only ]]; then
    echo "model=$MODEL modality=RGB-T gpus=1 single_process=1 output=$TASK_OUTPUT CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    printf '%q ' "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_groma_rgbt_zenith.py" --output "$TASK_OUTPUT"
    printf '\n'
    exit 0
fi
mkdir -p "$HF_HOME" "$CUDA_CACHE_PATH" "$TMPDIR"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
echo 'modality=RGB-T fusion=raw_A+B single_process=1; no DDP or inter-GPU communication'
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_groma_rgbt_zenith.py" --output "$TASK_OUTPUT" "$@"
