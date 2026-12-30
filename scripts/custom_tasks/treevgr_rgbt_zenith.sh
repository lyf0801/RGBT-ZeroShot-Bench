#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/karl_t_zenith/bin/python}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/treevgr/$TASK_RUN_ID}"
DEVICE="${TREEVGR_RGBT_DEVICE:-cuda:0}"
GPUS="${TREEVGR_RGBT_GPUS:-1}"
[[ "$GPUS" == 1 || "$GPUS" == 2 ]] || {
  echo 'TREEVGR_RGBT_GPUS must be 1 or 2' >&2; exit 2;
}
if [[ "$GPUS" == 2 && ! ${CUDA_VISIBLE_DEVICES+x} ]]; then
  export CUDA_VISIBLE_DEVICES=0,1
fi

unset PYTHONHOME PYTHONPATH
export PYTHONPATH="$PROJECT_ROOT/.venvs/treevgr_rec_zenith/flash_site:$PROJECT_ROOT/scripts:$PROJECT_ROOT"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="$PROJECT_ROOT/runs/task_tmp/treevgr_rgbt"
export PYTORCH_KERNEL_CACHE_PATH="$TMPDIR/torch_kernels" CUDA_CACHE_PATH="$TMPDIR/cuda_cache"
export CUDA_LAUNCH_BLOCKING="${TREEVGR_CUDA_LAUNCH_BLOCKING:-1}"
[[ "$CUDA_LAUNCH_BLOCKING" == 0 || "$CUDA_LAUNCH_BLOCKING" == 1 ]] || {
  echo 'TREEVGR_CUDA_LAUNCH_BLOCKING must be 0 or 1' >&2; exit 2;
}
mkdir -p "$TASK_OUTPUT" "$PYTORCH_KERNEL_CACHE_PATH" "$CUDA_CACHE_PATH"
[[ -x "$PYTHON" ]] || { echo "Missing TreeVGR Python: $PYTHON" >&2; exit 2; }
cd "$PROJECT_ROOT"

if [[ "${1:-}" == --plan-only ]]; then
  echo "model=treevgr modality=RGB-T output=$TASK_OUTPUT python=$PYTHON gpus=$GPUS device=$DEVICE"
  exit 0
fi
exec > >(tee -a "$TASK_OUTPUT.log") 2>&1
echo "model=treevgr modality=RGB-T fusion=native_Qwen2.5-VL_vision_merger_A+B output=$TASK_OUTPUT python=$PYTHON gpus=$GPUS device=$DEVICE CUDA_LAUNCH_BLOCKING=$CUDA_LAUNCH_BLOCKING"
if [[ "$GPUS" == 2 ]]; then
  exec "$PYTHON" -u -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 \
    "$PROJECT_ROOT/scripts/run_treevgr_rgbt_ddp.py" --output "$TASK_OUTPUT" "$@"
fi
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_treevgr_rgbt.py" \
  --output "$TASK_OUTPUT" --device "$DEVICE" --resume "$@"
