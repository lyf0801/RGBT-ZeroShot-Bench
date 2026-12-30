#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=youtuvl
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
PYTHON="$BASE/bin/python3.12"
export PYTHONHOME="$BASE" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export TORCH_HOME="$ZENITH_HOME/.cache/torch_youtuvl_zenith"
export CUDA_CACHE_PATH="$ZENITH_HOME/.cache/cuda_youtuvl_zenith"
mkdir -p "$TORCH_HOME" "$CUDA_CACHE_PATH"
export PROJECT_ROOT ZENITH_HOME
unset PYTHONPATH
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
"$PYTHON" -u -S - "$@" <<'PY'
import os, runpy, sys
from pathlib import Path
root=Path(os.environ['PROJECT_ROOT'])
base=Path(os.environ['ZENITH_HOME'])/'miniconda3/envs/GroundingAnything'
paths=[root/'.venvs/youtuvl_zenith/runtime',root/'.venvs/regionreasoner_zenith/runtime',root/'.venvs/egm/lib/python3.12/site-packages']
for path in paths:
    if not path.is_dir(): raise FileNotFoundError(path)
sys.path[:0]=[str(root),str(root/'scripts'),*(str(p) for p in paths)]
args=sys.argv[1:]
sys.argv=[str(root/'scripts/evaluate_youtuvl_zenith.py'),*args]
runpy.run_path(sys.argv[0],run_name='__main__')
PY
