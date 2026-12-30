#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=glip_l_rgb_efficiency
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
DATA_HOME="$(cd -- "$PROJECT_ROOT/../.." && pwd)"
BASE="$DATA_HOME/miniconda3/envs/GLIP"
PYTHON="$BASE/bin/python"
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
default_output="$PROJECT_ROOT/runs/efficiency_rgb/glip_l/$TASK_RUN_ID"
if [[ "${1:-}" == --diagnostic-limit || "${1:-}" == --plan-only ]]; then
    default_output="$PROJECT_ROOT/runs/efficiency_diagnostics/glip_l/$TASK_RUN_ID"
fi
TASK_OUTPUT="${TASK_OUTPUT:-$default_output}"
# Same dedicated GLIP environment. Add its existing editable source using this mount.
export PROJECT_ROOT PYTHON TASK_OUTPUT PYTHONHOME="$BASE" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${GLIP_TMPDIR:-$DATA_HOME/.tmp/glip}" TMP="${GLIP_TMPDIR:-$DATA_HOME/.tmp/glip}" TEMP="${GLIP_TMPDIR:-$DATA_HOME/.tmp/glip}"
export PYTHONPATH="$PROJECT_ROOT/vendor/glip-runtime:$PROJECT_ROOT/adapters/glip:$PROJECT_ROOT/scripts:$PROJECT_ROOT"
source "$SCRIPT_DIR/common.sh"
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_glip_l_rgb_efficiency.py" --output "$TASK_OUTPUT" "$@"
