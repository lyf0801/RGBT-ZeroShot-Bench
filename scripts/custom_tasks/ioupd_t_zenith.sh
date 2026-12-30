#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=ioupd
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
PYTHON="$BASE/bin/python3.12"
export PYTHONHOME="$BASE" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/ioupd/$TASK_RUN_ID}"
export HF_HOME="$ZENITH_HOME/.cache/huggingface_ioupd_t"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME="$ZENITH_HOME/.cache/torch_ioupd_zenith"
export CUDA_CACHE_PATH="$ZENITH_HOME/.cache/cuda_ioupd_zenith"
mkdir -p "$TORCH_HOME" "$CUDA_CACHE_PATH"
export PROJECT_ROOT ZENITH_HOME
unset PYTHONPATH
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT"; exit 2; }
"$PYTHON" -u -S - "$TASK_OUTPUT" "$@" <<'PY'
import os, runpy, sys
from pathlib import Path
root=Path(os.environ['PROJECT_ROOT'])
base=Path(os.environ['ZENITH_HOME'])/'miniconda3/envs/GroundingAnything'
paths=[root/'.venvs/ioupd_zenith/runtime',root/'.venvs/egm/lib/python3.12/site-packages']
for path in paths:
    if not path.is_dir(): raise FileNotFoundError(path)
sys.path[:0]=[str(root),str(root/'scripts'),*(str(p) for p in paths)]
output=sys.argv[1]
args=sys.argv[2:]
data=Path(os.environ['ZENITH_HOME'])/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
sys.argv=[str(root/'scripts/evaluate_ioupd_thermal_zenith.py'),'--output',output,'--data-root',str(data/'image_data'),'--split-root',str(data/'ref_data_shuffled'),'--resume',*args]
runpy.run_path(sys.argv[0],run_name='__main__')
PY
