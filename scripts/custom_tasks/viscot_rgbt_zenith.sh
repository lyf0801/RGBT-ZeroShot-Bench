#!/usr/bin/env bash
# VisCoT, one node; independent replicas, index modulo 8.
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/pytorch2.3.1"
PYTHON="${PYTHON:-$BASE/bin/python}"
GPUS="${VISCOT_RGBT_GPUS:-8}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/viscot/full}"
[[ "$GPUS" == 8 || "$GPUS" == 2 ]] || { echo 'Use 8 production GPUs or 2 isolated smoke GPUs' >&2; exit 2; }
[[ "$GPUS" == 8 || "$TASK_OUTPUT" != */full ]] || { echo 'Two-GPU smoke needs an isolated output' >&2; exit 2; }
[[ "${MLP_WORKER_NUM:-1}" == 1 ]] || { echo 'Use one node with 8 GPUs' >&2; exit 2; }
export PROJECT_ROOT ZENITH_HOME PYTHONHOME="$BASE" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export VISCOT_RGBT_GPUS="$GPUS" PYTHONUNBUFFERED=1
export HF_HOME="$ZENITH_HOME/.cache/huggingface_viscot_zenith"
export TRANSFORMERS_CACHE="$PROJECT_ROOT/checkpoints/hf_cache_viscot"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
unset PYTHONPATH
cd "$PROJECT_ROOT"
[[ -x "$PYTHON" ]] || { echo "Missing interpreter: $PYTHON" >&2; exit 2; }
if [[ "${1:-}" == --plan-only ]]; then
    echo "model=viscot modality=RGB-T nodes=1 gpus=$GPUS output=$TASK_OUTPUT python=$PYTHON"
    exit 0
fi
for arg in "$@"; do
    if [[ "$arg" == --check-only ]]; then
        exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/viscot_rgbt_bootstrap.py" "$TASK_OUTPUT" "$@"
    fi
done
mkdir -p "$HF_HOME" "$(dirname -- "$TASK_OUTPUT")"
if [[ "${WORLD_SIZE:-1}" != 1 && -n "${LOCAL_RANK:-}" ]]; then
    mkdir -p "$TASK_OUTPUT"
    exec > >(tee -a "$TASK_OUTPUT/worker_${RANK:-0}.log") 2>&1
    exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/viscot_rgbt_bootstrap.py" "$TASK_OUTPUT" "$@"
fi
exec > >(tee -a "${TASK_OUTPUT}.log") 2>&1
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
echo "model=viscot modality=RGB-T fusion=projected_raw_A+B nodes=1 gpus=$GPUS output=$TASK_OUTPUT python=$PYTHON"
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/viscot_rgbt_bootstrap.py" --launch "$TASK_OUTPUT" "$@"
