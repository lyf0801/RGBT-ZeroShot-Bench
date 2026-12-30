#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=ufo
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="$(cd "$PROJECT_ROOT/../.." && pwd)"
BASE="$ZENITH_HOME/miniconda3/envs/GroundingDINO"
PYTHON="$BASE/bin/python3.9"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/ufo/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_HOME PYTHONHOME="$BASE" PYTHONNOUSERSITE=1
export HF_HOME="$ZENITH_HOME/.cache/huggingface_ufo_zenith"
export TORCH_HOME="$ZENITH_HOME/.cache/torch_ufo_zenith" CUDA_CACHE_PATH="$ZENITH_HOME/.cache/cuda_ufo_zenith"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset PYTHONPATH
source "$SCRIPT_DIR/common.sh"
mkdir -p "$TORCH_HOME" "$CUDA_CACHE_PATH"
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
"$PYTHON" -u -S - "$TASK_OUTPUT" "$@" <<'PY'
import os,runpy,sys
from pathlib import Path
root=Path(os.environ['PROJECT_ROOT'])
base=Path(os.environ['ZENITH_HOME'])/'miniconda3/envs/GroundingDINO'
sys.path[:0]=[str(root),str(root/'scripts'),str(root/'.venvs/ufo_zenith/runtime'),str(root/'vendor/UFO_zenith'),str(base/'lib/python3.9/site-packages')]
output,*extra=sys.argv[1:]
data=Path(os.environ['ZENITH_HOME'])/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
script=root/'scripts/evaluate_ufo_thermal_zenith.py'
sys.argv=[str(script),'--output',output,'--data-root',str(data/'image_data'),'--split-root',str(data/'ref_data_shuffled'),'--resume',*extra]
runpy.run_path(str(script),run_name='__main__')
if '--check-only' not in extra:
    sys.argv=[str(root/'scripts/verify_mllm_zero_shot.py'),output]
    runpy.run_path(sys.argv[0],run_name='__main__')
PY
