#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=wevisone
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
PYTHON="$BASE/bin/python3.12"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
export PROJECT_ROOT ZENITH_HOME HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_wevisone_zenith}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHOME="$BASE" PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export PROJECT_ROOT ZENITH_HOME
unset PYTHONPATH
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
DATA_ROOT="$ZENITH_HOME/RGBTGrounding/dataset_and_pretrain_model/datasets/VG/image_data"
SPLIT_ROOT="$ZENITH_HOME/RGBTGrounding/dataset_and_pretrain_model/datasets/VG/ref_data_shuffled"
[[ -f "$PROJECT_ROOT/checkpoints/wevisone-vl-4b/official_assets_verified.json" ]] || { echo 'Official WeVisOne-VL checkpoint is not fully verified yet.'; exit 2; }
"$PYTHON" -u -S - "$TASK_OUTPUT" "$DATA_ROOT" "$SPLIT_ROOT" "$@" <<'PY'
import os,runpy,sys
from pathlib import Path
root=Path(os.environ['PROJECT_ROOT'])
base=Path(os.environ['ZENITH_HOME'])/'miniconda3/envs/GroundingAnything'
paths=[root/'.venvs/wevisone_zenith/runtime',base/'lib/python3.12/site-packages',root/'.venvs/egm/lib/python3.12/site-packages']
for path in paths:
    if not path.is_dir():raise FileNotFoundError(path)
sys.path[:0]=[str(root),str(root/'scripts'),*(str(p) for p in paths)]
script=root/'scripts/run_wevisone_parallel_zenith.py'
sys.argv=[str(script),'--output',sys.argv[1],'--data-root',sys.argv[2],'--split-root',sys.argv[3],'--workers','8',*sys.argv[4:]]
runpy.run_path(str(script),run_name='__main__')
PY
