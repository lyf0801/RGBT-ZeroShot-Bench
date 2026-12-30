#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=gemma4_e4b
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
PYTHON="$BASE/bin/python3.12"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/gemma4_e4b/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_HOME PYTHONHOME="$BASE" PYTHONNOUSERSITE=1
export HF_HOME="$ZENITH_HOME/.cache/huggingface_gemma4_e4b_zenith"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME="$ZENITH_HOME/.cache/torch_gemma4_e4b_zenith"
export CUDA_CACHE_PATH="$ZENITH_HOME/.cache/cuda_gemma4_e4b_zenith"
export TMPDIR="$PROJECT_ROOT/runs/task_tmp/gemma4_e4b_t/$TASK_RUN_ID"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$TMPDIR"
unset PYTHONPATH
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec "$PYTHON" -u -S - --model-key gemma4_e4b --output "$TASK_OUTPUT" --resume \
  --data-root "$ZENITH_HOME/RGBTGrounding/dataset_and_pretrain_model/datasets/VG/image_data" \
  --split-root "$ZENITH_HOME/RGBTGrounding/dataset_and_pretrain_model/datasets/VG/ref_data_shuffled" "$@" <<'PY'
import runpy,sys
from pathlib import Path
import os
root=Path(os.environ["PROJECT_ROOT"])
runpy.run_path(str(root/"scripts/gemma4_bootstrap_zenith.py"),run_name="gemma4_thermal_environment")
script=root/"scripts/evaluate_gemma4_thermal_zenith.py"
sys.argv=[str(script),*sys.argv[1:]]
runpy.run_path(str(script),run_name="__main__")
PY
