#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
PYTHON="$BASE/bin/python3.12"
MODEL=univgr1
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/univgr1/$TASK_RUN_ID}"
if [[ ! -v CUDA_VISIBLE_DEVICES ]]; then export CUDA_VISIBLE_DEVICES=0; fi
export PROJECT_ROOT ZENITH_HOME PYTHONHOME="$BASE" PYTHONNOUSERSITE=1
export HF_HOME="$ZENITH_HOME/.cache/huggingface_univgr1_zenith"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
unset PYTHONPATH
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT"; exit 2; }
"$PYTHON" -u -S - "$TASK_OUTPUT" "$@" <<'BOOT'
import os,sys,runpy
from pathlib import Path
r=Path(os.environ['PROJECT_ROOT']);home=Path(os.environ['ZENITH_HOME'])
extra=[r/'.venvs/univgr1_t_zenith/runtime']
for p in extra:
    if not p.is_dir():raise FileNotFoundError(p)
sys.path[:0]=[str(r),str(r/'scripts'),*[str(p) for p in extra]]
s=r/'scripts/evaluate_univgr1_thermal_zenith.py';data=home/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
sys.argv=[str(s),'--output',sys.argv[1],'--data-root',str(data/'image_data'),'--split-root',str(data/'ref_data_shuffled'),'--device','cuda:0','--resume',*sys.argv[2:]]
runpy.run_path(str(s),run_name='__main__')
if '--check-only' not in sys.argv:
    sys.argv=[str(r/'scripts/verify_mllm_zero_shot.py'),sys.argv[sys.argv.index('--output')+1]]
    runpy.run_path(sys.argv[0],run_name='__main__')
BOOT
