#!/usr/bin/env bash
# One native frozen replica.
set -Eeuo pipefail
MODEL=locateanything
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/pytorch2.3.1"
PYTHON="${PYTHON:-$BASE/bin/python3.10}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/locateanything/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_HOME PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHOME="$BASE"
unset PYTHONPATH
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$ZENITH_HOME/.cache/huggingface_locateanything_rgbt" XDG_CACHE_HOME="$ZENITH_HOME/.cache/locateanything_rgbt"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" TORCH_HOME="$XDG_CACHE_HOME/torch"
export TMPDIR="$ZENITH_HOME/.tmp/locateanything_rgbt" TMP="$ZENITH_HOME/.tmp/locateanything_rgbt" TEMP="$ZENITH_HOME/.tmp/locateanything_rgbt"
if [[ "${1:-}" == --plan-only ]]; then
    echo "model=$MODEL modality=RGB-T gpus=1 single_process=1 output=$TASK_OUTPUT CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    printf '%q ' "$PYTHON" -u -S "$PROJECT_ROOT/scripts/locateanything_rgbt_bootstrap.py" "$PROJECT_ROOT/scripts/evaluate_locateanything_rgbt.py" --output "$TASK_OUTPUT"
    printf '\n'
    exit 0
fi
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
echo 'modality=RGB-T raw_A+B complete MoonViT/projector; native ground_single/hybrid sampled2048; single_process=1'
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/locateanything_rgbt_bootstrap.py" "$PROJECT_ROOT/scripts/evaluate_locateanything_rgbt.py" --output "$TASK_OUTPUT" "$@"
