#!/usr/bin/env bash
# Single-GPU thermal entry; original RGB runtime and dependencies are reused.
set -Eeuo pipefail
MODEL=vlxseek
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
ZENITH_PYTHON_BASE="${ZENITH_PYTHON_BASE:-$ZENITH_HOME/miniconda3/envs/GroundingAnything}"
PYTHON="$ZENITH_PYTHON_BASE/bin/python3.12"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/vlxseek/$TASK_RUN_ID}"
export ZENITH_PROJECT_ROOT="$PROJECT_ROOT" ZENITH_DATA_HOME="$ZENITH_HOME"
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_vlxseek_zenith}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
export PYTHONHOME="$ZENITH_PYTHON_BASE"
export TORCH_HOME="${TORCH_HOME:-$ZENITH_HOME/.cache/torch_vlxseek_zenith}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$ZENITH_HOME/.cache/cuda_vlxseek_zenith}"
export TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/vlxseek_t/$TASK_RUN_ID}"
unset PYTHONPATH
mkdir -p "$TORCH_HOME" "$CUDA_CACHE_PATH" "$TMPDIR"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
"$PYTHON" -u -S - --output "$TASK_OUTPUT" \
    --data-root "$ZENITH_HOME/RGBTGrounding/dataset_and_pretrain_model/datasets/VG/image_data" \
    --split-root "$ZENITH_HOME/RGBTGrounding/dataset_and_pretrain_model/datasets/VG/ref_data_shuffled" \
    --resume "$@" <<'PYCODE'
import os, runpy, sys
from pathlib import Path
root = Path(os.environ['ZENITH_PROJECT_ROOT'])
paths = [root/'vendor/VLXSeek_zenith', root/'.venvs/vlxseek_zenith/runtime', root/'.venvs/egm/lib/python3.12/site-packages']
for path in paths:
    if not path.is_dir():
        raise FileNotFoundError(f'Missing relocated dependency directory: {path}')
sys.path[:0] = [str(root), str(root/'scripts'), *(str(p) for p in paths)]
sys.argv[0] = str(root/'scripts/evaluate_vlxseek_thermal_zenith.py')
runpy.run_path(sys.argv[0], run_name='__main__')
PYCODE
