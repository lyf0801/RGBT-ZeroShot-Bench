#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/locateanything_t_zenith/bin/python}"
GPUS="${REXOMNI_RGBT_GPUS:-8}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/rexomni/$TASK_RUN_ID}"
if [[ "$GPUS" != 8 && "$GPUS" != 2 ]]; then echo 'Use 8 GPUs for production or 2 for isolated smoke' >&2; exit 2; fi
if [[ "$GPUS" != 8 && "$TASK_OUTPUT" == */full ]]; then echo 'Reduced smoke must use an isolated output' >&2; exit 2; fi
export ZENITH_HOME PROJECT_ROOT PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_rexomni_rgbt}"
export TORCH_HOME="${TORCH_HOME:-$ZENITH_HOME/.cache/rexomni_rgbt/torch}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$ZENITH_HOME/.cache/rexomni_rgbt/cuda}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
unset PYTHONHOME PYTHONPATH
if [[ "${MLP_WORKER_NUM:-1}" != 1 ]]; then echo 'Rex-Omni RGB-T requires one node' >&2; exit 2; fi
if [[ "${1:-}" == --plan-only ]]; then
  echo "model=rexomni modality=RGB-T nodes=1 gpus=$GPUS output=$TASK_OUTPUT python=$PYTHON"
  exit 0
fi
mkdir -p "$HF_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$(dirname -- "$TASK_OUTPUT")"
cd "$PROJECT_ROOT"
[[ -x "$PYTHON" ]] || { echo "Missing Rex-Omni Python: $PYTHON" >&2; exit 2; }
for arg in "$@"; do
  if [[ "$arg" == --check-only ]]; then
    exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_rexomni_rgbt_ddp.py" --output "$TASK_OUTPUT" --expected-world-size "$GPUS" "$@"
  fi
done
if [[ "${WORLD_SIZE:-1}" != 1 && -n "${LOCAL_RANK:-}" ]]; then
  mkdir -p "$TASK_OUTPUT"
  exec > >(tee -a "$TASK_OUTPUT/worker_${RANK:-0}.log") 2>&1
else
  exec > >(tee -a "${TASK_OUTPUT}.log") 2>&1
fi
echo "model=rexomni modality=RGB-T fusion=raw_A+B dtype=BF16 attention=SDPA nodes=1 gpus=$GPUS output=$TASK_OUTPUT python=$PYTHON"
if [[ "${WORLD_SIZE:-1}" != 1 && -n "${LOCAL_RANK:-}" ]]; then
  exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_rexomni_rgbt_ddp.py" --output "$TASK_OUTPUT" --expected-world-size "$GPUS" "$@"
fi
exec "$PYTHON" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$GPUS" \
  --log_dir "$TASK_OUTPUT/ddp_logs" --tee 3 \
  "$PROJECT_ROOT/scripts/evaluate_rexomni_rgbt_ddp.py" --output "$TASK_OUTPUT" --expected-world-size "$GPUS" "$@"
