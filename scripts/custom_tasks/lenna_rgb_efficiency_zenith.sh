#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
MODEL=lenna_rgb_efficiency
PYTHON="$ZENITH_HOME/miniconda3/envs/pytorch2.3.1/bin/python3.10"
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == "scheduler default" ]]; then
    echo 'Set CUDA_VISIBLE_DEVICES to exactly one GPU, for example: CUDA_VISIBLE_DEVICES=0 bash scripts/custom_tasks/lenna_rgb_efficiency_zenith.sh' >&2
    exit 2
fi
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/lenna/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_HOME MODEL PYTHON TASK_OUTPUT ZENITH_PROJECT_ROOT="$PROJECT_ROOT"
export ZENITH_DATA_HOME="$ZENITH_HOME" PYTHONHOME="$ZENITH_HOME/miniconda3/envs/pytorch2.3.1"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_lenna_efficiency}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export TORCH_HOME="${TORCH_HOME:-$ZENITH_HOME/.cache/torch_lenna_efficiency}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$ZENITH_HOME/.cache/cuda_lenna_efficiency}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ZENITH_HOME/.cache/lenna_efficiency}"
TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/lenna_rgb_efficiency/$TASK_RUN_ID}"
export TMPDIR TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME" "$TMPDIR" "$(dirname -- "$TASK_OUTPUT")"
[[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON" >&2; exit 2; }
[[ -d "$PROJECT_ROOT/.venvs/lenna_zenith/runtime" ]] || { echo "Missing Lenna dependencies: $PROJECT_ROOT/.venvs/lenna_zenith/runtime" >&2; exit 2; }
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
source "$SCRIPT_DIR/common.sh"
"$PYTHON" -S - "$TASK_OUTPUT" "$@" <<'PY'
import os
import runpy
import sys
from pathlib import Path

root = Path(os.environ['ZENITH_PROJECT_ROOT'])
paths = [root / 'scripts', root / 'vendor/Lenna_zenith',
         root / '.venvs/lenna_zenith/runtime', root]
for path in paths:
    if not path.is_dir():
        raise FileNotFoundError(path)
sys.path[:0] = [str(path) for path in paths]
entry = root / 'scripts/evaluate_lenna_rgb_efficiency.py'
sys.argv = [str(entry), '--output', sys.argv[1], *sys.argv[2:]]
runpy.run_path(str(entry), run_name='__main__')
PY
