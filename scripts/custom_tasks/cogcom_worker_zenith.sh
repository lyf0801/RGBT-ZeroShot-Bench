#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=cogcom
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/pytorch2.3.1"
PYTHON="$BASE/bin/python3.10"
export PROJECT_ROOT ZENITH_HOME PYTHONHOME="$BASE" PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DS_BUILD_OPS=0 WANDB_MODE=disabled
export HF_HOME="$ZENITH_HOME/.cache/huggingface_cogcom_zenith"
export XDG_CACHE_HOME="$ZENITH_HOME/.cache/cogcom_zenith"
export MPLCONFIGDIR="$ZENITH_HOME/.cache/matplotlib_cogcom_zenith"
export SAT_HOME="$ZENITH_HOME/.cache/sat_cogcom_zenith"
export TORCH_HOME="$ZENITH_HOME/.cache/torch_cogcom_zenith"
export TORCH_EXTENSIONS_DIR="$ZENITH_HOME/.cache/torch_extensions_cogcom_zenith"
export TRITON_CACHE_DIR="$ZENITH_HOME/.cache/triton_cogcom_zenith/${COGCOM_SHARD_ID:-0}"
export CUDA_CACHE_PATH="$ZENITH_HOME/.cache/cuda_cogcom_zenith/${COGCOM_SHARD_ID:-0}"
export LD_LIBRARY_PATH="$BASE/lib/python3.10/site-packages/torch/lib:$BASE/lib:${LD_LIBRARY_PATH:-}"
mkdir -p "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$SAT_HOME" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH"
unset PYTHONPATH
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
"$PYTHON" -u -S - "$@" <<'PY'
import os, runpy, sys
from pathlib import Path
root = Path(os.environ['PROJECT_ROOT'])
base = Path(os.environ['PYTHONHOME'])
sys.path[:0] = [str(root), str(root/'scripts'), str(root/'.venvs/cogcom_zenith/runtime'), str(base/'lib/python3.10/site-packages')]
script = root/'scripts/evaluate_cogcom_zenith.py'
sys.argv = [str(script), *sys.argv[1:]]
runpy.run_path(str(script), run_name='__main__')
PY
