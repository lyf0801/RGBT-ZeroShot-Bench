#!/usr/bin/env bash
# Single-node sample-parallel RGB-T inference; original index % WORKERS.
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd -- "$PROJECT_ROOT/../.." && pwd)}"
PYTHON_BASE="${PYTHON_BASE:-$ZENITH_HOME/miniconda3/envs/GroundingAnything}"
PYTHON="${PYTHON:-$PYTHON_BASE/bin/python3.12}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/wedetect_ref/full}"
WORKERS="${WORKERS:-8}"
export PROJECT_ROOT ZENITH_HOME PYTHONHOME="$PYTHON_BASE"
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_wedetect_rgbt}"
export HF_MODULES_CACHE="${HF_MODULES_CACHE:-$HF_HOME/modules}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ZENITH_HOME/.cache/wedetect_rgbt}"
export TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/wedetect_rgbt}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
unset PYTHONPATH
mkdir -p "$(dirname -- "$TASK_OUTPUT")" "$TMPDIR" "$HF_HOME" "$XDG_CACHE_HOME"
cd -- "$PROJECT_ROOT"
[[ -x "$PYTHON" ]] || { echo "Missing interpreter: $PYTHON" >&2; exit 2; }
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
exec > >(tee -a "${TASK_OUTPUT}.log") 2>&1
echo "model=wedetect modality=RGB-T workers=$WORKERS output=$TASK_OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-scheduler default}"
"$PYTHON" -u -S scripts/rgbt_native_bootstrap_zenith.py --profile wedetect --launch --workers "$WORKERS"     --output "$TASK_OUTPUT" --num-shards "$WORKERS" --resume --reset-empty-protocol "$@"
for arg in "$@"; do
    if [[ "$arg" == --check-only ]]; then exit 0; fi
done
"$PYTHON" -S scripts/verify_mllm_zero_shot.py "$TASK_OUTPUT"
echo "Completed: $TASK_OUTPUT/metrics.json"
