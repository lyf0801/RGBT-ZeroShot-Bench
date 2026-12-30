#!/usr/bin/env bash
# RealVLG-R1 GSPO Bbox 3B: one node, eight frozen inference replicas.
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
PYTHON="${PYTHON:-$BASE/bin/python3.12}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/realvlgr1/$TASK_RUN_ID}"
BOOT="$PROJECT_ROOT/scripts/realvlgr1_rgbt_bootstrap.py"
ENTRY="$PROJECT_ROOT/scripts/evaluate_realvlgr1_rgbt_ddp.py"
GPUS="${REALVLGR1_RGBT_GPUS:-8}"
if [[ "$GPUS" != 8 && "$GPUS" != 2 ]]; then
    echo 'Use eight GPUs for production or two for an isolated diagnostic' >&2
    exit 2
fi
if [[ "${MLP_WORKER_NUM:-1}" != 1 ]]; then
    echo 'RealVLG RGB-T requires one node; allocate 8 GPUs x 1 node' >&2
    exit 2
fi
if [[ "$GPUS" != 8 && "$TASK_OUTPUT" == */full ]]; then
    echo 'Production full requires eight GPUs; reduced-rank diagnostics must use isolated TASK_OUTPUT' >&2
    exit 2
fi
export PROJECT_ROOT ZENITH_HOME PYTHONHOME="$BASE" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$ZENITH_HOME/.cache/huggingface_realvlgr1_rgbt"
export TORCH_HOME="$ZENITH_HOME/.cache/realvlgr1_rgbt/torch"
export CUDA_CACHE_PATH="$ZENITH_HOME/.cache/realvlgr1_rgbt/cuda"
export TMPDIR="$ZENITH_HOME/.tmp/realvlgr1_rgbt"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
unset PYTHONPATH
if [[ "${1:-}" == --plan-only ]]; then
    echo "model=realvlgr1 modality=RGB-T nodes=1 gpus=$GPUS output=$TASK_OUTPUT python=$PYTHON"
    exit 0
fi
mkdir -p "$HF_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$TMPDIR" "$(dirname -- "$TASK_OUTPUT")"
cd "$PROJECT_ROOT"
if [[ ! -x "$PYTHON" ]]; then
    echo "Missing base Python: $PYTHON" >&2
    exit 2
fi
for arg in "$@"; do
    if [[ "$arg" == --check-only ]]; then
        exec "$PYTHON" -u -S "$BOOT" "$ENTRY" --output "$TASK_OUTPUT" --expected-world-size "$GPUS" "$@"
    fi
done
# PyTorchDDP platforms may already enter once per rank; never nest torchrun.
if [[ "${WORLD_SIZE:-1}" != 1 && -n "${LOCAL_RANK:-}" ]]; then
    mkdir -p "$TASK_OUTPUT"
    if [[ "${RANK:-0}" == 0 ]]; then
        exec > >(tee -a "$TASK_OUTPUT/worker_${RANK:-0}.log" "${TASK_OUTPUT}.log") 2>&1
    else
        exec > >(tee -a "$TASK_OUTPUT/worker_${RANK:-0}.log") 2>&1
    fi
    exec "$PYTHON" -u -S "$BOOT" "$ENTRY" --output "$TASK_OUTPUT" --expected-world-size "$GPUS" "$@"
fi
exec > >(tee -a "${TASK_OUTPUT}.log") 2>&1
echo "model=realvlgr1 modality=RGB-T fusion=raw_A+B nodes=1 gpus=$GPUS output=$TASK_OUTPUT python=$PYTHON"
exec "$PYTHON" -u -S "$BOOT" --torchrun --standalone --nnodes=1 --nproc_per_node="$GPUS" \
    --no-python "$PYTHON" -u -S "$BOOT" "$ENTRY" --output "$TASK_OUTPUT" --expected-world-size "$GPUS" "$@"
