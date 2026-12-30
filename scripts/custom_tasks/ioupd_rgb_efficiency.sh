#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=ioupd_rgb_efficiency
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
PYTHON="$BASE/bin/python3.12"
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/ioupd/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_HOME PYTHON TASK_OUTPUT PYTHONHOME="$BASE" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export TORCH_HOME="${TORCH_HOME:-$ZENITH_HOME/.cache/torch_ioupd_efficiency}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$ZENITH_HOME/.cache/cuda_ioupd_efficiency}"
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_ioupd_zenith}"
unset PYTHONPATH
mkdir -p "$TORCH_HOME" "$CUDA_CACHE_PATH" "$HF_HOME"
source "$SCRIPT_DIR/common.sh"
"$PYTHON" -u -S - "$TASK_OUTPUT" "$@" <<'PY'
import os, runpy, sys
from pathlib import Path
root = Path(os.environ['PROJECT_ROOT'])
paths = [root / '.venvs/ioupd_zenith/runtime', root / '.venvs/egm/lib/python3.12/site-packages']
for path in paths:
    if not path.is_dir():
        raise FileNotFoundError(path)
sys.path[:0] = [str(root), str(root / 'scripts'), *(str(path) for path in paths)]
entry = root / 'scripts/evaluate_ioupd_rgb_efficiency.py'
sys.argv = [str(entry), '--output', sys.argv[1], *sys.argv[2:]]
runpy.run_path(str(entry), run_name='__main__')
PY
