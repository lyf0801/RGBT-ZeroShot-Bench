#!/usr/bin/env bash
# Single-GPU evaluation.
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
PYTHON="$BASE/bin/python3.12"
MODEL=onevision2
TASK_RUN_ID="${TASK_RUN_ID:-full}"
MODE="${ONEVISION2_MODE:-worker}"
# Default to GPU 0 only when no device selection was supplied.
if [[ ! -v CUDA_VISIBLE_DEVICES ]]; then export CUDA_VISIBLE_DEVICES=0; fi
export PROJECT_ROOT ZENITH_HOME MODEL TASK_RUN_ID
export HF_HOME="$ZENITH_HOME/.cache/huggingface_onevision2_zenith"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHOME="$BASE" PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export TORCH_HOME="$ZENITH_HOME/.cache/torch_onevision2_zenith"
export CUDA_CACHE_PATH="$ZENITH_HOME/.cache/cuda_onevision2_zenith"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH"
unset PYTHONPATH
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
if [[ "$MODE" == worker ]]; then
    DATA_ROOT="$ZENITH_HOME/RGBTGrounding/dataset_and_pretrain_model/datasets/VG/image_data"
    SPLIT_ROOT="$ZENITH_HOME/RGBTGrounding/dataset_and_pretrain_model/datasets/VG/ref_data_shuffled"
    "$PYTHON" -u -S "$PROJECT_ROOT/scripts/onevision2_bootstrap_zenith.py" worker \
        --output "$TASK_OUTPUT" --data-root "$DATA_ROOT" --split-root "$SPLIT_ROOT" \
        --device cuda:0 --resume "$@"
else
    "$PYTHON" -u -S "$PROJECT_ROOT/scripts/onevision2_bootstrap_zenith.py" "$MODE" "$@"
fi
