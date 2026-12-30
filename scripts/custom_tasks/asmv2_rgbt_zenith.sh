#!/usr/bin/env bash
# ASMv2-13B RGB-T: frozen FP16 weights, raw corresponding visual sum, one node x8.
set -Eeuo pipefail
LAUNCHER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$LAUNCHER_DIR/../.." && pwd)}"
ASM_DATA_HOME="${ASM_DATA_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
ASM_PYTHON_BASE="${ASM_PYTHON_BASE:-$ASM_DATA_HOME/miniconda3/envs/pytorch2.3.1}"
PYTHON="$ASM_PYTHON_BASE/bin/python3.10"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/asmv2/$TASK_RUN_ID}"
export PROJECT_ROOT ASM_DATA_HOME ASM_PYTHON_BASE
export PYTHONHOME="$ASM_PYTHON_BASE" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$ASM_DATA_HOME/.cache/huggingface_asmv2}"
export TORCH_HOME="${TORCH_HOME:-$ASM_DATA_HOME/.cache/torch_asmv2}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$ASM_DATA_HOME/.cache/cuda_asmv2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
unset PYTHONPATH
cd "$PROJECT_ROOT"
if [[ ! -x "$PYTHON" ]]; then
    echo "Missing validated ASMv2 interpreter: $PYTHON" >&2
    exit 2
fi
PLAN_ONLY=0
for arg in "$@"; do [[ "$arg" == --plan-only ]] && PLAN_ONLY=1; done
if [[ "$PLAN_ONLY" == 0 ]]; then
    mkdir -p "$TORCH_HOME" "$CUDA_CACHE_PATH" "$(dirname -- "$TASK_OUTPUT")"
    exec > >(tee -a "${TASK_OUTPUT}.log") 2>&1
fi
echo "model=asmv2 modality=RGB-T fusion=raw_A+B dtype=FP16 nodes=1 gpus=8 output=$TASK_OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-scheduler default}"
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/run_asmv2_rgbt_parallel_zenith.py" --output "$TASK_OUTPUT" "$@"
