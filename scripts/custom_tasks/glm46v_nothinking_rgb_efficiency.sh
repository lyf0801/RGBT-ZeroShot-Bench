#!/usr/bin/env bash
# Use the native non-thinking RGB inference settings.
set -Eeuo pipefail
MODEL=glm46v_nothinking_rgb_efficiency
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
NONTHINKING_HOME="$(cd -- "$PROJECT_ROOT/../.." && pwd)"
NONTHINKING_PYTHON_BASE="$NONTHINKING_HOME/miniconda3/envs/GroundingAnything"
PYTHON="$NONTHINKING_PYTHON_BASE/bin/python3.12"
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
default_output="$PROJECT_ROOT/runs/efficiency_rgb/glm46v_nothinking/$TASK_RUN_ID"
if [[ "${1:-}" == --diagnostic-limit || "${1:-}" == --plan-only ]]; then
    default_output="$PROJECT_ROOT/runs/efficiency_diagnostics/glm46v_nothinking/$TASK_RUN_ID"
fi
TASK_OUTPUT="${TASK_OUTPUT:-$default_output}"
export PROJECT_ROOT NONTHINKING_HOME NONTHINKING_PYTHON_BASE
export PYTHON TASK_OUTPUT PYTHONHOME="$NONTHINKING_PYTHON_BASE" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="${HF_HOME:-$NONTHINKING_HOME/.cache/huggingface_glm46v_nothinking}"
unset PYTHONPATH
source "$SCRIPT_DIR/common.sh"
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/glm46v_nothinking_rgb_efficiency_bootstrap.py" --output "$TASK_OUTPUT" "$@"
