#!/usr/bin/env bash
# APE FP32 RGB evaluation on one GPU.
# One Python process/model load: warmup, timing, then one fixed-sample GMAC profile.
set -Eeuo pipefail
MODEL=ape_rgb_efficiency
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
APE_DATA_HOME="${APE_DATA_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
APE_PYTHON_BASE="${APE_PYTHON_BASE:-$APE_DATA_HOME/miniconda3/envs/pytorch2.3.1}"
PYTHON="$APE_PYTHON_BASE/bin/python3.10"
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
default_output="$PROJECT_ROOT/runs/efficiency_rgb/ape/$TASK_RUN_ID"
if [[ "${1:-}" == --diagnostic-limit || "${1:-}" == --plan-only ]]; then
  default_output="$PROJECT_ROOT/runs/efficiency_diagnostics/ape/$TASK_RUN_ID"
fi
TASK_OUTPUT="${TASK_OUTPUT:-$default_output}"
export PROJECT_ROOT APE_DATA_HOME APE_PYTHON_BASE
export PYTHONHOME="$APE_PYTHON_BASE" PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset PYTHONPATH
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
ENTRY="$PROJECT_ROOT/scripts/ape_rgb_efficiency_bootstrap.py"
if [[ "${1:-}" == "--plan-only" ]]; then
  shift
  exec "$PYTHON" -u -S "$ENTRY" --output "$TASK_OUTPUT" --phase plan "$@"
fi
if [[ "${1:-}" == "--diagnostic-limit" ]]; then
  exec "$PYTHON" -u -S "$ENTRY" --output "$TASK_OUTPUT" --phase all "$@"
fi
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    exec "$PYTHON" -u -S "$ENTRY" --help
fi
if (( $# )); then
  echo "Usage: bash scripts/custom_tasks/ape_rgb_efficiency.sh [--plan-only]"
  exit 2
fi
exec "$PYTHON" -u -S "$ENTRY" --output "$TASK_OUTPUT" --phase all
