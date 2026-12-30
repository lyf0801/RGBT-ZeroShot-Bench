#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/rexseek_official_zenith/bin/python}"
GPUS="${REXSEEK_RGBT_GPUS:-8}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/rexseek/$TASK_RUN_ID}"
if [[ "$GPUS" != 8 && "$GPUS" != 2 ]]; then
  echo 'Use 8 GPUs for full evaluation or 2 GPUs for isolated smoke.' >&2
  exit 2
fi
if [[ "$GPUS" != 8 && "$TASK_OUTPUT" == */full ]]; then
  echo 'Two-GPU smoke must use a separate output directory.' >&2
  exit 2
fi
if [[ "${MLP_WORKER_NUM:-1}" != 1 ]]; then
  echo 'GroundingDINO + RexSeek RGB-T requires one node with all ranks local.' >&2
  exit 2
fi
export PROJECT_ROOT ZENITH_HOME PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PROJECT_ROOT/.venvs/rexseek_official_zenith/site:$PROJECT_ROOT/.venvs/griffong_t_zenith/runtime:$PROJECT_ROOT/vendor/GroundingDINO:$PROJECT_ROOT/vendor/RexSeek:$PROJECT_ROOT/scripts:$PROJECT_ROOT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_rexseek_rgbt}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ZENITH_HOME/.cache/rexseek_rgbt}"
export TORCH_HOME="${TORCH_HOME:-$XDG_CACHE_HOME/torch}" CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$XDG_CACHE_HOME/cuda}"
export TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/rexseek_rgbt}"
unset PYTHONHOME
mkdir -p "$HF_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$TMPDIR" "$(dirname -- "$TASK_OUTPUT")"
cd "$PROJECT_ROOT"
[[ -x "$PYTHON" ]] || { echo "Missing RexSeek Python: $PYTHON" >&2; exit 2; }
"$PYTHON" -c 'import torch, transformers, timm; print("RexSeek runtime:", torch.__version__, transformers.__version__, timm.__version__, "visible GPUs", torch.cuda.device_count())'
if [[ "${WORLD_SIZE:-1}" != 1 && -n "${LOCAL_RANK:-}" ]]; then
  mkdir -p "$TASK_OUTPUT"
  exec > >(tee -a "$TASK_OUTPUT/worker_${RANK:-0}.log") 2>&1
else
  exec > >(tee -a "${TASK_OUTPUT}.log") 2>&1
fi
echo "model=groundingdino_rexseek modality=RGB-T fusion=raw_A_plus_T_at_OGC_pyramid_and_RexSeek_CLIP_ConvNeXt_ROI nodes=1 gpus=$GPUS output=$TASK_OUTPUT python=$PYTHON"
if [[ "${WORLD_SIZE:-1}" != 1 && -n "${LOCAL_RANK:-}" ]]; then
  exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_rexseek_rgbt_ddp.py" --output "$TASK_OUTPUT" --expected-world-size "$GPUS" "$@"
fi
exec "$PYTHON" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$GPUS" \
  --log_dir "$TASK_OUTPUT/ddp_logs" --tee 3 \
  "$PROJECT_ROOT/scripts/evaluate_rexseek_rgbt_ddp.py" --output "$TASK_OUTPUT" --expected-world-size "$GPUS" "$@"
