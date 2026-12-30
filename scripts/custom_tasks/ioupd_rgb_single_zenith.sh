#!/usr/bin/env bash
set -Eeuo pipefail

MODEL=ioupd
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
PYTHON="$BASE/bin/python3.12"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgb/ioupd/$TASK_RUN_ID}"

export PROJECT_ROOT ZENITH_HOME PYTHON TASK_OUTPUT
export PYTHONHOME="$BASE" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export ZENITH_HOME
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_ioupd_rgb}"
export TORCH_HOME="${TORCH_HOME:-$ZENITH_HOME/.cache/torch_ioupd_rgb}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$ZENITH_HOME/.cache/cuda_ioupd_rgb}"
unset PYTHONPATH
export PYTHONPATH="$PROJECT_ROOT/.venvs/ioupd_zenith/runtime:$PROJECT_ROOT/.venvs/egm/lib/python3.12/site-packages:$PROJECT_ROOT/scripts:$PROJECT_ROOT"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH"
source "$SCRIPT_DIR/common.sh"

[[ -x "$PYTHON" ]] || { echo "Missing IoU-PD interpreter: $PYTHON" >&2; exit 2; }
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }

"$PYTHON" -u -S - "$TASK_OUTPUT" "$@" <<'PY'
import os, runpy, sys
from pathlib import Path

root = Path(os.environ['PROJECT_ROOT'])
base = Path(os.environ['ZENITH_HOME']) / 'miniconda3/envs/GroundingAnything'
paths = [root / '.venvs/ioupd_zenith/runtime', root / '.venvs/egm/lib/python3.12/site-packages']
for path in paths:
    if not path.is_dir():
        raise FileNotFoundError(path)
sys.path[:0] = [str(root), str(root / 'scripts'), *(str(path) for path in paths)]
data = Path(os.environ['ZENITH_HOME']) / 'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
entry = root / 'scripts/evaluate_ioupd_zenith.py'
sys.argv = [str(entry), '--output', os.environ['TASK_OUTPUT'],
            '--data-root', str(data / 'image_data'), '--split-root', str(data / 'ref_data_shuffled'),
            '--device', 'cuda:0', '--resume', *sys.argv[2:]]
runpy.run_path(str(entry), run_name='__main__')
PY
