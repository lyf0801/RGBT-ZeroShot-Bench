#!/usr/bin/env bash
# Single-GPU RGB-T evaluation for official WeVisOne-VL-4B.
set -Eeuo pipefail
MODEL=wevisone
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
PYTHON="$BASE/bin/python3.12"
export PROJECT_ROOT ZENITH_HOME PYTHONHOME="$BASE" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_wevisone_rgbt}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export TORCH_HOME="$ZENITH_HOME/.cache/torch_wevisone_rgbt"
export CUDA_CACHE_PATH="$ZENITH_HOME/.cache/cuda_wevisone_rgbt"
export TMPDIR="$PROJECT_ROOT/runs/task_tmp/wevisone_rgbt"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/wevisone/full}"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$TMPDIR"
unset PYTHONPATH
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
DATA_ROOT="$ZENITH_HOME/RGBTGrounding/dataset_and_pretrain_model/datasets/VG/image_data"
SPLIT_ROOT="$ZENITH_HOME/RGBTGrounding/dataset_and_pretrain_model/datasets/VG/ref_data_shuffled"
"$PYTHON" -u -S - "$TASK_OUTPUT" "$DATA_ROOT" "$SPLIT_ROOT" "$@" <<'PYCODE'
import os, runpy, sys
from pathlib import Path
root=Path(os.environ['PROJECT_ROOT'])
base=Path(os.environ['ZENITH_HOME'])/'miniconda3/envs/GroundingAnything'
paths=[root/'.venvs/wevisone_zenith/runtime',base/'lib/python3.12/site-packages',root/'.venvs/egm/lib/python3.12/site-packages']
for path in paths:
    if not path.is_dir(): raise FileNotFoundError(path)
sys.path[:0]=[str(root),str(root/'scripts'),*(str(p) for p in paths)]
data=Path(sys.argv[2]);split=Path(sys.argv[3]);script=root/'scripts/evaluate_wevisone_rgbt_zenith.py'
sys.argv=[str(script),'--output',sys.argv[1],'--data-root',str(data),'--split-root',str(split),'--resume',*sys.argv[4:]]
runpy.run_path(str(script),run_name='__main__')
PYCODE
