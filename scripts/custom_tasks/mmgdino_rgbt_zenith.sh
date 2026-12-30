#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON="${PYTHON:-$ZENITH_HOME/miniconda3/envs/GroundingDINO/bin/python}"
GPUS="${MMGDINO_RGBT_GPUS:-8}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/mmgdino_swin_l/$TASK_RUN_ID}"
if [[ "$GPUS" != 8 && "$GPUS" != 2 ]]; then
  echo 'Use 8 GPUs for full evaluation or 2 GPUs for isolated smoke.' >&2
  exit 2
fi
if [[ "$GPUS" != 8 && "$TASK_OUTPUT" == */full ]]; then
  echo 'Two-GPU smoke must use an isolated output directory.' >&2
  exit 2
fi
if [[ "${MLP_WORKER_NUM:-1}" != 1 ]]; then
  echo 'MM-GroundingDINO RGB-T requires one node with all ranks local.' >&2
  exit 2
fi
export PROJECT_ROOT ZENITH_HOME PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PROJECT_ROOT/vendor/mmgdino-runtime:$PROJECT_ROOT/adapters/mmgdino:$PROJECT_ROOT/scripts:$PROJECT_ROOT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/mmgdino_swin_l_rgbt}"
unset PYTHONHOME
mkdir -p "$TMPDIR" "$(dirname -- "$TASK_OUTPUT")"
cd "$PROJECT_ROOT"
[[ -x "$PYTHON" ]] || { echo "Missing MM-GroundingDINO Python: $PYTHON" >&2; exit 2; }
"$PYTHON" -c 'import torch, mmcv, mmengine, mmdet; print("MM-GDINO runtime:", torch.__version__, mmcv.__version__, mmengine.__version__, mmdet.__version__)'
if [[ "${WORLD_SIZE:-1}" != 1 && -n "${LOCAL_RANK:-}" ]]; then
  mkdir -p "$TASK_OUTPUT"
  exec > >(tee -a "$TASK_OUTPUT/worker_${RANK:-0}.log") 2>&1
else
  exec > >(tee -a "${TASK_OUTPUT}.log") 2>&1
fi
echo "model=mmgdino_swin_l modality=RGB-T fusion=raw_elementwise_swin_fpn_rgb_plus_thermal nodes=1 gpus=$GPUS output=$TASK_OUTPUT python=$PYTHON"
if [[ "${WORLD_SIZE:-1}" != 1 && -n "${LOCAL_RANK:-}" ]]; then
  exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_mmgdino_rgbt_ddp.py" --output "$TASK_OUTPUT" --expected-world-size "$GPUS" "$@"
fi
exec "$PYTHON" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$GPUS" \
  --log_dir "$TASK_OUTPUT/ddp_logs" --tee 3 \
  "$PROJECT_ROOT/scripts/evaluate_mmgdino_rgbt_ddp.py" --output "$TASK_OUTPUT" --expected-world-size "$GPUS" "$@"
