#!/usr/bin/env bash
# Artemis-3B RGB-T: frozen BF16 weights, post-vision raw sum, one node x8.
set -Eeuo pipefail
LAUNCHER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$LAUNCHER_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
ZENITH_PYTHON_BASE="${ZENITH_PYTHON_BASE:-$ZENITH_HOME/miniconda3/envs/GroundingAnything}"
PYTHON="$ZENITH_PYTHON_BASE/bin/python3.12"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/artemis/$TASK_RUN_ID}"
export ZENITH_PROJECT_ROOT="$PROJECT_ROOT" ZENITH_DATA_HOME="$ZENITH_HOME"
export PYTHONHOME="$ZENITH_PYTHON_BASE" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_artemis_zenith}"
export TORCH_HOME="${TORCH_HOME:-$ZENITH_HOME/.cache/torch_artemis_zenith}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$ZENITH_HOME/.cache/cuda_artemis_zenith}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
unset PYTHONPATH
cd "$PROJECT_ROOT"
if [[ ! -x "$PYTHON" ]]; then
    echo "Missing validated Artemis interpreter: $PYTHON" >&2
    exit 2
fi
PLAN_ONLY=0
for arg in "$@"; do [[ "$arg" == --plan-only ]] && PLAN_ONLY=1; done
if [[ "$PLAN_ONLY" == 0 ]]; then
    mkdir -p "$TORCH_HOME" "$CUDA_CACHE_PATH" "$(dirname -- "$TASK_OUTPUT")"
    exec > >(tee -a "${TASK_OUTPUT}.log") 2>&1
fi
echo "model=artemis modality=RGB-T fusion=raw_A+B dtype=BF16 attention=FA2 nodes=1 gpus=8 output=$TASK_OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-scheduler default}"
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/run_artemis_rgbt_parallel_zenith.py" --output "$TASK_OUTPUT" "$@"
