#!/usr/bin/env bash
# Four independent GPU replicas with stable sample shards and automatic resume.
set -Eeuo pipefail
ZENITH_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$ZENITH_SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
ZENITH_PYTHON_BASE="${ZENITH_PYTHON_BASE:-$ZENITH_HOME/miniconda3/envs/pytorch2.3.1}"
export PROJECT_ROOT ZENITH_HOME ZENITH_PYTHON_BASE
export ZENITH_PROJECT_ROOT="$PROJECT_ROOT" PYTHONHOME="$ZENITH_PYTHON_BASE" PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export TORCH_HOME="${TORCH_HOME:-$ZENITH_HOME/.cache/torch_covlm_zenith}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$ZENITH_HOME/.cache/cuda_covlm_zenith}"
mkdir -p "$TORCH_HOME" "$CUDA_CACHE_PATH"
unset PYTHONPATH
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgb/covlm/$TASK_RUN_ID}"
export TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/covlm_supervisor}"
mkdir -p "$TMPDIR"
cd "$PROJECT_ROOT"
exec "$ZENITH_PYTHON_BASE/bin/python3.10" -S - --output "$TASK_OUTPUT" "$@" <<'PY'
import os,runpy,sys
from pathlib import Path
root=Path(os.environ['ZENITH_PROJECT_ROOT'])
sys.path[:0]=[str(root/'scripts'),str(root/'vendor/CoVLM_zenith/transformers/src'),str(root/'vendor/CoVLM_zenith/YOLOX'),str(root/'vendor/CoVLM_zenith'),str(root/'.venvs/covlm_zenith/runtime'),str(root/'.venvs/lenna_zenith/runtime')]
sys.argv[0]=str(root/'scripts/run_covlm_parallel_zenith.py')
runpy.run_path(sys.argv[0],run_name='__main__')
PY
