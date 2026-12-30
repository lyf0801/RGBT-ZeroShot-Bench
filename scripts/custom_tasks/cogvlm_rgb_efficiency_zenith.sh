#!/usr/bin/env bash
# Reuse the RGB interpreter and startup settings.
set -Eeuo pipefail
MODEL=cogvlm_rgb_efficiency
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
PYTHON="$PROJECT_ROOT/.venvs/cogvlm/bin/python"
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
default_output="$PROJECT_ROOT/runs/efficiency_rgb/cogvlm/$TASK_RUN_ID"
if [[ "${1:-}" == --diagnostic-limit || "${1:-}" == --plan-only ]]; then
    default_output="$PROJECT_ROOT/runs/efficiency_diagnostics/cogvlm/$TASK_RUN_ID"
fi
TASK_OUTPUT="${TASK_OUTPUT:-$default_output}"
export PROJECT_ROOT PYTHON TASK_OUTPUT PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
unset PYTHONHOME PYTHONPATH
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_cogvlm_rgb_efficiency.py" --output "$TASK_OUTPUT" "$@"
