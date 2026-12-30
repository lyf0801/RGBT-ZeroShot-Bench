#!/usr/bin/env bash
# One node, eight inference replicas; original split sample index % 8.
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd -- "$PROJECT_ROOT/../.." && pwd)}"
PYTHON_BASE="${PYTHON_BASE:-$ZENITH_HOME/miniconda3/envs/GroundingAnything}"
PYTHON="${PYTHON:-$PYTHON_BASE/bin/python3.12}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/youtuvl/full}"
WORKERS="${WORKERS:-8}"
export PROJECT_ROOT ZENITH_HOME PYTHONHOME="$PYTHON_BASE" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_youtuvl_rgbt}"
export HF_MODULES_CACHE="${HF_MODULES_CACHE:-$HF_HOME/modules}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export TORCH_HOME="$ZENITH_HOME/.cache/torch_youtuvl_rgbt"
export CUDA_CACHE_PATH="$ZENITH_HOME/.cache/cuda_youtuvl_rgbt"
export TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/youtuvl_rgbt}"
unset PYTHONPATH
mkdir -p "$(dirname -- "$TASK_OUTPUT")" "$HF_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$TMPDIR"
cd -- "$PROJECT_ROOT"
[[ -x "$PYTHON" ]] || { echo "Missing interpreter: $PYTHON" >&2; exit 2; }
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
exec > >(tee -a "${TASK_OUTPUT}.log") 2>&1
echo "model=youtuvl_rgbt workers=$WORKERS output=$TASK_OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-scheduler default}"
DATA="$ZENITH_HOME/RGBTGrounding/dataset_and_pretrain_model/datasets/VG"
"$PYTHON" -u -S scripts/youtuvl_rgbt_bootstrap_zenith.py --launch --workers "$WORKERS" \
    --output "$TASK_OUTPUT" --data-root "$DATA/image_data" --split-root "$DATA/ref_data_shuffled" \
    --num-shards "$WORKERS" --resume --reset-empty-protocol "$@"
for arg in "$@"; do
    if [[ "$arg" == --check-only ]]; then exit 0; fi
done
"$PYTHON" -S scripts/verify_mllm_zero_shot.py "$TASK_OUTPUT"
echo "Completed: $TASK_OUTPUT/metrics.json"
