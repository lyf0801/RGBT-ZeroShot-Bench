#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=artemis
ZENITH_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$ZENITH_SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
ZENITH_PYTHON_BASE="${ZENITH_PYTHON_BASE:-$ZENITH_HOME/miniconda3/envs/GroundingAnything}"
PYTHON="$ZENITH_PYTHON_BASE/bin/python3.12"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_artemis_zenith}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
# The moved interpreter still contains its former Conda prefix. Set its new
# stdlib explicitly; -S bypasses obsolete venv .pth paths and startup hooks.
export PYTHONHOME="$ZENITH_PYTHON_BASE"
export TORCH_HOME="${TORCH_HOME:-$ZENITH_HOME/.cache/torch_artemis_zenith}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$ZENITH_HOME/.cache/cuda_artemis_zenith}"
mkdir -p "$TORCH_HOME" "$CUDA_CACHE_PATH"
unset PYTHONPATH
export ZENITH_PROJECT_ROOT="$PROJECT_ROOT"
export ZENITH_DATA_HOME="$ZENITH_HOME"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
"$PYTHON" -u -S - --output "$TASK_OUTPUT" --workers "${WORKERS:-8}" "$@" <<'PY'
import os
import runpy
import sys
from pathlib import Path

root = Path(os.environ['ZENITH_PROJECT_ROOT'])
# Dedicated artemis dependencies first; reuse relocated base packages read-only.
paths = [root/'vendor/Artemis_zenith/qwen_vl_utils', root/'.venvs/artemis_zenith/runtime', root/'.venvs/egm/lib/python3.12/site-packages']
for path in paths:
    if not path.is_dir():
        raise FileNotFoundError(f'Missing relocated dependency directory: {path}')
sys.path[:0] = [str(root), str(root / 'scripts')] + [str(path) for path in paths]
# Dataset all/rgb links also retain the former absolute prefix. Build a private
# image view in this task's temp directory; leave the shared dataset untouched.
script = root / 'scripts/run_artemis_parallel_zenith.py'
sys.argv[0] = str(script)
runpy.run_path(str(script), run_name='__main__')
PY
