#!/usr/bin/env bash
# One frozen native OneVision-2 replica.
set -Eeuo pipefail
MODEL=onevision2
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
PYTHON="${PYTHON:-$BASE/bin/python3.12}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/onevision2/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_HOME PYTHONHOME="$BASE" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset PYTHONPATH
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$ZENITH_HOME/.cache/huggingface_onevision2_rgbt" XDG_CACHE_HOME="$ZENITH_HOME/.cache/onevision2_rgbt"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TMPDIR="$ZENITH_HOME/.tmp/onevision2_rgbt" TMP="$ZENITH_HOME/.tmp/onevision2_rgbt" TEMP="$ZENITH_HOME/.tmp/onevision2_rgbt"
if [[ "${1:-}" == --plan-only ]]; then
    echo "model=$MODEL modality=RGB-T gpus=1 single_process=1 output=$TASK_OUTPUT CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    printf '%q ' "$PYTHON" -u -S "$PROJECT_ROOT/scripts/onevision2_rgbt_bootstrap.py" "$PROJECT_ROOT/scripts/evaluate_onevision2_rgbt.py" --output "$TASK_OUTPUT"
    printf '\n'
    exit 0
fi
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
echo 'modality=RGB-T raw_A+B complete native visual+merger before original Qwen3 language decode; single_process=1'
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/onevision2_rgbt_bootstrap.py" "$PROJECT_ROOT/scripts/evaluate_onevision2_rgbt.py" --output "$TASK_OUTPUT" "$@"
