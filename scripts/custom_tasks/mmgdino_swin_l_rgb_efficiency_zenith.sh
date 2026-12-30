#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
MODEL=mmgdino_swin_l_rgb_efficiency
PYTHON="${PYTHON:-$ZENITH_HOME/miniconda3/envs/GroundingDINO/bin/python}"
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/mmgdino_swin_l/$TASK_RUN_ID}"
[[ -n "${CUDA_VISIBLE_DEVICES:-}" && "$CUDA_VISIBLE_DEVICES" != "scheduler default" ]] || { echo 'Set CUDA_VISIBLE_DEVICES to one GPU.' >&2; exit 2; }
export PROJECT_ROOT ZENITH_HOME MODEL PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PROJECT_ROOT/vendor/mmgdino-runtime:$PROJECT_ROOT/adapters/mmgdino:$PROJECT_ROOT/scripts:$PROJECT_ROOT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/mmgdino_swin_l_rgb_efficiency}"; export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p "$TMPDIR" "$(dirname -- "$TASK_OUTPUT")"
[[ -x "$PYTHON" ]] || { echo "Missing MM-GroundingDINO Python: $PYTHON" >&2; exit 2; }
cd "$PROJECT_ROOT"
"$PYTHON" -c 'import torch,mmcv,mmengine,mmdet; print("MM-GDINO runtime:",torch.__version__,mmcv.__version__,mmengine.__version__,mmdet.__version__)'
echo "model=MM-GroundingDINO-Swin-L modality=RGB efficiency output=$TASK_OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_mmgdino_swin_l_rgb_efficiency.py" --output "$TASK_OUTPUT" "$@"
