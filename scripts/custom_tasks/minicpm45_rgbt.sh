#!/usr/bin/env bash
# One frozen native MiniCPM replica.
set -Eeuo pipefail
MODEL=minicpm45
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
PYTHON="${PYTHON:-$BASE/bin/python3.12}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/minicpm45/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_HOME PYTHONHOME="$BASE" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset PYTHONPATH
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$ZENITH_HOME/.cache/huggingface_minicpm45_rgbt" XDG_CACHE_HOME="$ZENITH_HOME/.cache/minicpm45_rgbt"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TMPDIR="$ZENITH_HOME/.tmp/minicpm45_rgbt" TMP="$ZENITH_HOME/.tmp/minicpm45_rgbt" TEMP="$ZENITH_HOME/.tmp/minicpm45_rgbt"
if [[ "${1:-}" == --plan-only ]]; then
    echo "model=$MODEL modality=RGB-T gpus=1 single_process=1 output=$TASK_OUTPUT CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    printf '%q ' "$PYTHON" -u -S "$PROJECT_ROOT/scripts/minicpm45_rgbt_bootstrap.py" "$PROJECT_ROOT/scripts/evaluate_minicpm45_rgbt.py" --output "$TASK_OUTPUT"
    printf '\n'
    exit 0
fi
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
echo 'modality=RGB-T raw_A+B all native sliced SigLIP+Resampler tokens before original language decode; single_process=1'
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/minicpm45_rgbt_bootstrap.py" "$PROJECT_ROOT/scripts/evaluate_minicpm45_rgbt.py" --output "$TASK_OUTPUT" "$@"
