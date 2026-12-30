#!/usr/bin/env bash
set -Eeuo pipefail
: "${MODEL:?Set MODEL to gemma4_e4b}"
case "$MODEL" in gemma4_e4b) ;; *) echo 'Unknown model'; exit 2;; esac
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
PYTHON="$BASE/bin/python3.12"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
MODE="${GEMMA4_MODE:-parallel}"
export PROJECT_ROOT ZENITH_HOME MODEL TASK_RUN_ID
export HF_HOME="$ZENITH_HOME/.cache/huggingface_${MODEL}_zenith"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHOME="$BASE" PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export TORCH_HOME="$ZENITH_HOME/.cache/torch_${MODEL}_zenith"
export CUDA_CACHE_PATH="$ZENITH_HOME/.cache/cuda_${MODEL}_zenith"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH"
unset PYTHONPATH
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
if [[ "$MODE" == parallel ]]; then
    DATA_ROOT="${DATA_ROOT:-$ZENITH_HOME/RGBTGrounding/dataset_and_pretrain_model/datasets/VG/image_data}"
    SPLIT_ROOT="${SPLIT_ROOT:-$ZENITH_HOME/RGBTGrounding/dataset_and_pretrain_model/datasets/VG/ref_data_shuffled}"
    "$PYTHON" -u -S "$PROJECT_ROOT/scripts/gemma4_bootstrap_zenith.py" "$MODEL" parallel \
        --output "$TASK_OUTPUT" --data-root "$DATA_ROOT" --split-root "$SPLIT_ROOT" \
        --workers "${GEMMA4_WORKERS:-8}" "$@"
else
    "$PYTHON" -u -S "$PROJECT_ROOT/scripts/gemma4_bootstrap_zenith.py" "$MODEL" "$MODE" "$@"
fi
