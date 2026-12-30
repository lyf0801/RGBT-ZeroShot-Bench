#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=glip_l
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/GLIP"
PYTHON="$BASE/bin/python3.9"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/glip_l/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_HOME PYTHONHOME="$BASE" PYTHONNOUSERSITE=1
export HF_HOME="$ZENITH_HOME/.cache/huggingface_glip_t_zenith"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME="$ZENITH_HOME/.cache/torch_glip_t_zenith"
export CUDA_CACHE_PATH="$ZENITH_HOME/.cache/cuda_glip_t_zenith"
export TMPDIR="$ZENITH_HOME/.tmp/glip_t_zenith"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$TMPDIR"
export PYTHONPATH="$PROJECT_ROOT/vendor/glip-runtime:$PROJECT_ROOT/adapters/glip:$PROJECT_ROOT/scripts:$PROJECT_ROOT"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_glip_l_thermal_zenith.py" --output "$TASK_OUTPUT" --resume "$@"
