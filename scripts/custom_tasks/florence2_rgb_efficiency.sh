#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=florence2_rgb_efficiency
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
DATA_HOME="$(cd -- "$PROJECT_ROOT/../.." && pwd)"
PYTHON="$PROJECT_ROOT/.venvs/florence2/bin/python"
RUNTIME="$PROJECT_ROOT/.venvs/griffong/runtime"
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
default_output="$PROJECT_ROOT/runs/efficiency_rgb/florence2/$TASK_RUN_ID"
if [[ "${1:-}" == --diagnostic-limit || "${1:-}" == --plan-only ]]; then
    default_output="$PROJECT_ROOT/runs/efficiency_diagnostics/florence2/$TASK_RUN_ID"
    if [[ ! -x "$PYTHON" ]]; then
        # Existing read-only relocation of the original runtime; smoke only.
        PYTHON="$PROJECT_ROOT/.venvs/florence2_t_zenith/bin/python"
        RUNTIME="$PROJECT_ROOT/.venvs/florence2_t_zenith/runtime"
        export FLORENCE_LOCAL_RELOCATION=1
    fi
else
    unset FLORENCE_LOCAL_RELOCATION
fi
TASK_OUTPUT="${TASK_OUTPUT:-$default_output}"
unset PYTHONHOME PYTHONPATH
export PROJECT_ROOT PYTHON TASK_OUTPUT PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PATH="$(dirname "$PYTHON"):$PATH"
export TMPDIR="$DATA_HOME/.tmp/florence2" TMP="$DATA_HOME/.tmp/florence2" TEMP="$DATA_HOME/.tmp/florence2"
export HF_HOME="$DATA_HOME/.cache/huggingface_florence2" XDG_CACHE_HOME="$DATA_HOME/.cache/florence2"
export TRANSFORMERS_CACHE="$HF_HOME" TORCH_HOME="$XDG_CACHE_HOME/torch"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PROJECT_ROOT/scripts/florence2_runtime_shims:$PROJECT_ROOT/.venvs/griffong/lib/python3.12/site-packages:$RUNTIME"
source "$SCRIPT_DIR/common.sh"
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_florence2_rgb_efficiency.py" --output "$TASK_OUTPUT" "$@"
