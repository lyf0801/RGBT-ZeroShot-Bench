#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=ufo_rgbt
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/GroundingDINO"
PYTHON="$BASE/bin/python3.9"
export PROJECT_ROOT ZENITH_HOME PYTHONHOME="$BASE" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export TORCH_HOME="$ZENITH_HOME/.cache/torch_ufo_zenith" CUDA_CACHE_PATH="$ZENITH_HOME/.cache/cuda_ufo_zenith"
mkdir -p "$TORCH_HOME" "$CUDA_CACHE_PATH"
unset PYTHONPATH
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
"$PYTHON" -u -S - "$@" <<'PY'
import os, runpy, sys
from pathlib import Path
root=Path(os.environ['PROJECT_ROOT'])
base=Path(os.environ['ZENITH_HOME'])/'miniconda3/envs/GroundingDINO'
paths=[root/'.venvs/ufo_zenith/runtime',root/'vendor/UFO_zenith',base/'lib/python3.9/site-packages']
for path in paths:
    if not path.is_dir(): raise FileNotFoundError(path)
sys.path[:0]=[str(root),str(root/'scripts'),*(str(path) for path in paths)]
sys.argv=[str(root/'scripts/evaluate_ufo_rgbt_zenith.py'),*sys.argv[1:]]
runpy.run_path(sys.argv[0],run_name='__main__')
PY
