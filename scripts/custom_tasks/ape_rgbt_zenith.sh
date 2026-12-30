#!/usr/bin/env bash
# APE-L_D RGB-T: frozen shared FP32 weights; raw backbone feature sum; 8 shards.
# Run eight workers on one node.
set -Eeuo pipefail
LAUNCHER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$LAUNCHER_DIR/../.." && pwd)}"
APE_DATA_HOME="${APE_DATA_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
APE_PYTHON_BASE="${APE_PYTHON_BASE:-$APE_DATA_HOME/miniconda3/envs/pytorch2.3.1}"
PYTHON="$APE_PYTHON_BASE/bin/python3.10"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/ape/$TASK_RUN_ID}"
export PROJECT_ROOT APE_DATA_HOME APE_PYTHON_BASE TASK_OUTPUT
export PYTHONHOME="$APE_PYTHON_BASE" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
unset PYTHONPATH
cd "$PROJECT_ROOT"
if [[ ! -x "$PYTHON" ]]; then
    echo "Missing original APE FP32 interpreter: $PYTHON" >&2
    exit 2
fi
PLAN_ONLY=0
for arg in "$@"; do [[ "$arg" == --plan-only ]] && PLAN_ONLY=1; done
if [[ "$PLAN_ONLY" == 0 ]]; then
    mkdir -p "$(dirname -- "$TASK_OUTPUT")"
    exec > >(tee -a "${TASK_OUTPUT}.log") 2>&1
fi
echo "model=ape modality=RGB-T fusion=raw_A+B precision=FP32 output=$TASK_OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-scheduler default}"
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/run_ape_rgbt_parallel_zenith.py" --output "$TASK_OUTPUT" --nodes 1 --gpus-per-node 8 "$@"
