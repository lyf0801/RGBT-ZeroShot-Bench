#!/usr/bin/env bash
# One GPU; use the same dependency view as the native VisionReasoner T entry.
set -Eeuo pipefail
MODEL=visionreasoner
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
PYTHON="$BASE/bin/python3.12"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/visionreasoner/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_HOME PYTHONHOME="$BASE" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export HF_HOME="$ZENITH_HOME/.cache/huggingface_visionreasoner_zenith"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME="$ZENITH_HOME/.cache/torch_visionreasoner_zenith"
export CUDA_CACHE_PATH="$ZENITH_HOME/.cache/cuda_visionreasoner_zenith"
export TMPDIR="$PROJECT_ROOT/runs/task_tmp/visionreasoner_rgbt/$TASK_RUN_ID"
unset PYTHONPATH
mkdir -p "$TORCH_HOME" "$CUDA_CACHE_PATH" "$TMPDIR"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
if [[ "${1:-}" == --plan-only ]]; then
    echo "model=$MODEL modality=RGB-T gpus=1 single_process=1 output=$TASK_OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-scheduler default}"
    exit 0
fi
DATA_ROOT="$ZENITH_HOME/RGBTGrounding/dataset_and_pretrain_model/datasets/VG/image_data"
SPLIT_ROOT="$ZENITH_HOME/RGBTGrounding/dataset_and_pretrain_model/datasets/VG/ref_data_shuffled"
"$PYTHON" -u -S - "$TASK_OUTPUT" "$DATA_ROOT" "$SPLIT_ROOT" "$@" <<'PY'
import os, runpy, sys
from pathlib import Path
root = Path(os.environ['PROJECT_ROOT'])
paths = [root / '.venvs/visionreasoner_zenith/runtime', root / '.venvs/egm/lib/python3.12/site-packages']
for path in paths:
    if not path.is_dir():
        raise FileNotFoundError(path)
sys.path[:0] = [str(root), str(root / 'scripts'), str(root / 'vendor/VisionReasoner_zenith'), *(str(p) for p in paths)]
script = root / 'scripts/evaluate_visionreasoner_rgbt_zenith.py'
sys.argv = [str(script), '--output', sys.argv[1], '--data-root', sys.argv[2], '--split-root', sys.argv[3], *sys.argv[4:]]
runpy.run_path(str(script), run_name='__main__')
PY
