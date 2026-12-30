#!/usr/bin/env bash
# APE-L_D T-only zero-shot evaluation; one GPU, batch=1.
set -Eeuo pipefail
MODEL=ape
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
APE_DATA_HOME="${APE_DATA_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
APE_PYTHON_BASE="${APE_PYTHON_BASE:-$APE_DATA_HOME/miniconda3/envs/pytorch2.3.1}"
PYTHON="$APE_PYTHON_BASE/bin/python3.10"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/ape/$TASK_RUN_ID}"
export PROJECT_ROOT APE_DATA_HOME APE_PYTHON_BASE
export PYTHONHOME="$APE_PYTHON_BASE" PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset PYTHONPATH
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/ape_thermal_bootstrap.py" --output "$TASK_OUTPUT" "$@"
