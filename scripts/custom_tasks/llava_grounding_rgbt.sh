#!/usr/bin/env bash
# One frozen LLaVA-Grounding replica on one GPU.
set -Eeuo pipefail
MODEL=llava_grounding
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/pytorch2.3.1"
PYTHON="${PYTHON:-$BASE/bin/python3.10}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/llava_grounding/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_HOME PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
export PYTHONHOME="$BASE"
export PYTHONPATH="$PROJECT_ROOT/scripts:$PROJECT_ROOT"
export PATH="$(dirname "$PYTHON"):$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$ZENITH_HOME/.cache/huggingface_llava_grounding_rgbt"
export XDG_CACHE_HOME="$ZENITH_HOME/.cache/llava_grounding_rgbt"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TMPDIR="$ZENITH_HOME/.tmp/llava_grounding_rgbt" TMP="$ZENITH_HOME/.tmp/llava_grounding_rgbt" TEMP="$ZENITH_HOME/.tmp/llava_grounding_rgbt"
if [[ "${1:-}" == --plan-only ]]; then
    echo "model=$MODEL modality=RGB-T gpus=1 single_process=1 output=$TASK_OUTPUT CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    printf '%q ' "$PYTHON" -u -S "$PROJECT_ROOT/scripts/llava_grounding_rgbt_bootstrap.py" "$PROJECT_ROOT/scripts/evaluate_llava_grounding_rgbt.py" --output "$TASK_OUTPUT"
    printf '\n'
    exit 0
fi
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
echo 'modality=RGB-T fusion=raw_A+B single_process=1; CLIP/projector AND all OpenSeeD backbone levels; native (with grounding), greedy1000 and first direct box'
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/llava_grounding_rgbt_bootstrap.py" "$PROJECT_ROOT/scripts/evaluate_llava_grounding_rgbt.py" --output "$TASK_OUTPUT" "$@"
