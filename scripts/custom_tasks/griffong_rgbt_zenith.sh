#!/usr/bin/env bash
# One GPU/process; current native Griffon REC + visual raw A+B.
set -Eeuo pipefail
MODEL=griffong
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
GRIFFONG_PYTHON_BASE="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
PYTHON="$GRIFFONG_PYTHON_BASE/bin/python3.12"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/griffong/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_HOME
export PYTHONHOME="$GRIFFONG_PYTHON_BASE" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HOME="$ZENITH_HOME/.cache/huggingface_griffong_rgbt"
export CUDA_CACHE_PATH="$ZENITH_HOME/.cache/cuda_griffong_rgbt"
export TMPDIR="$ZENITH_HOME/.tmp/griffong_rgbt_$$"
unset PYTHONPATH
if [[ "${1:-}" == --plan-only ]]; then
    echo "model=$MODEL modality=RGB-T gpus=1 single_process=1 output=$TASK_OUTPUT CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    printf '%q ' "$PYTHON" -u -S "$PROJECT_ROOT/scripts/griffong_rgbt_bootstrap_zenith.py" --output "$TASK_OUTPUT"
    printf '\n'
    exit 0
fi
mkdir -p "$HF_HOME" "$CUDA_CACHE_PATH" "$TMPDIR"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
echo 'modality=RGB-T fusion=raw_A+B single_process=1; no DDP or inter-GPU communication'
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/griffong_rgbt_bootstrap_zenith.py" --output "$TASK_OUTPUT" "$@"
