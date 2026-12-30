#!/usr/bin/env bash
# Single-GPU T-only; same native WeVisOne engine and dependencies as RGB.
set -Eeuo pipefail
MODEL=wevisone
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
PYTHON="$BASE/bin/python3.12"
export PROJECT_ROOT ZENITH_HOME PYTHONHOME="$BASE" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HF_HOME="$ZENITH_HOME/.cache/huggingface_wevisone_t"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME="$ZENITH_HOME/.cache/torch_wevisone_zenith"
export CUDA_CACHE_PATH="$ZENITH_HOME/.cache/cuda_wevisone_t"
export TMPDIR="$PROJECT_ROOT/runs/task_tmp/wevisone_t"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
EVALUATOR_ARGS=()
while (($#)); do
  case "$1" in
    --output)
      [[ $# -ge 2 ]] || { echo '--output requires a directory' >&2; exit 2; }
      TASK_OUTPUT="$2"; shift 2 ;;
    --output=*) TASK_OUTPUT="${1#*=}"; shift ;;
    *) EVALUATOR_ARGS+=("$1"); shift ;;
  esac
done
export TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/wevisone/full}"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$TMPDIR"
unset PYTHONPATH
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
"$PYTHON" -u -S - "$TASK_OUTPUT" "${EVALUATOR_ARGS[@]}" <<'PYCODE'
import os, runpy, sys
from pathlib import Path
root=Path(os.environ['PROJECT_ROOT'])
base=Path(os.environ['ZENITH_HOME'])/'miniconda3/envs/GroundingAnything'
paths=[root/'.venvs/wevisone_zenith/runtime',base/'lib/python3.12/site-packages',root/'.venvs/egm/lib/python3.12/site-packages']
for path in paths:
    if not path.is_dir(): raise FileNotFoundError(path)
sys.path[:0]=[str(root),str(root/'scripts'),*(str(p) for p in paths)]
data=Path(os.environ['ZENITH_HOME'])/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
script=root/'scripts/evaluate_wevisone_thermal_zenith.py'
sys.argv=[str(script),'--output',sys.argv[1],'--data-root',str(data/'image_data'),'--split-root',str(data/'ref_data_shuffled'),'--resume','--num-shards','1','--shard-id','0',*sys.argv[2:]]
check_only='--check-only' in sys.argv
runpy.run_path(str(script),run_name='__main__')
if not check_only:
    sys.argv=[str(root/'scripts/verify_mllm_zero_shot.py'),sys.argv[sys.argv.index('--output')+1]]
    runpy.run_path(sys.argv[0],run_name='__main__')
PYCODE
