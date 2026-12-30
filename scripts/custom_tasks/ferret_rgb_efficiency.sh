#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=ferret_rgb_efficiency
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
DATA_HOME="$(cd -- "$PROJECT_ROOT/../.." && pwd)"
PYTHON="$PROJECT_ROOT/.venvs/ferret/bin/python"
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
default_output="$PROJECT_ROOT/runs/efficiency_rgb/ferret/$TASK_RUN_ID"
if [[ "${1:-}" == --diagnostic-limit || "${1:-}" == --plan-only ]]; then
    default_output="$PROJECT_ROOT/runs/efficiency_diagnostics/ferret/$TASK_RUN_ID"
    if [[ ! -x "$PYTHON" ]]; then
        # Reuse the Ferret packages for diagnostics if the interpreter link is stale.
        PYTHON="$PROJECT_ROOT/.venvs/ferret_t_zenith/bin/python"
        export FERRET_LOCAL_RELOCATION=1
    fi
else
    unset FERRET_LOCAL_RELOCATION
fi
TASK_OUTPUT="${TASK_OUTPUT:-$default_output}"
export PROJECT_ROOT PYTHON TASK_OUTPUT PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$DATA_HOME/.cache/huggingface_ferret"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset PYTHONHOME PYTHONPATH
source "$SCRIPT_DIR/common.sh"
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_ferret_rgb_efficiency.py" --output "$TASK_OUTPUT" "$@"
