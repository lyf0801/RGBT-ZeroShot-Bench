#!/usr/bin/env bash
# One frozen Moondream3.1 replica on one GPU.
set -Eeuo pipefail
MODEL=moondream31
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
PYTHON="${PYTHON:-$BASE/bin/python3.12}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/moondream31/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_HOME PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
export PYTHONHOME="$BASE"
export PYTHONPATH="$PROJECT_ROOT/scripts:$PROJECT_ROOT"
export PATH="$(dirname "$PYTHON"):$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$ZENITH_HOME/.cache/huggingface_moondream31_rgbt"
export XDG_CACHE_HOME="$ZENITH_HOME/.cache/moondream31_rgbt"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TMPDIR="$ZENITH_HOME/.tmp/moondream31_rgbt" TMP="$ZENITH_HOME/.tmp/moondream31_rgbt" TEMP="$ZENITH_HOME/.tmp/moondream31_rgbt"
if [[ "${1:-}" == --plan-only ]]; then
    echo "model=$MODEL modality=RGB-T gpus=1 single_process=1 output=$TASK_OUTPUT CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    printf '%q ' "$PYTHON" -u -S "$PROJECT_ROOT/scripts/moondream31_rgbt_bootstrap.py" "$PROJECT_ROOT/scripts/evaluate_moondream31_rgbt.py" --output "$TASK_OUTPUT"
    printf '\n'
    exit 0
fi
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
echo 'modality=RGB-T raw_A+B after native global/local image projection; original Photon detect and native graphs/FP8MoE; single_process=1'
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/moondream31_rgbt_bootstrap.py" "$PROJECT_ROOT/scripts/evaluate_moondream31_rgbt.py" --output "$TASK_OUTPUT" "$@"
