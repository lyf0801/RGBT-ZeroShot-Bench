#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
ASM_DATA_HOME="$(cd -- "$PROJECT_ROOT/../.." && pwd)"
MODEL=asmv2_rgb_efficiency
PYTHON="$PROJECT_ROOT/.venvs/asmv2/bin/python"
PYTHON_FLAGS=()
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
default_output="$PROJECT_ROOT/runs/efficiency_rgb/asmv2/$TASK_RUN_ID"
if [[ "${1:-}" == --diagnostic-limit || "${1:-}" == --plan-only ]]; then
    default_output="$PROJECT_ROOT/runs/efficiency_diagnostics/asmv2/$TASK_RUN_ID"
fi
TASK_OUTPUT="${TASK_OUTPUT:-$default_output}"
export HF_HOME="$ASM_DATA_HOME/.cache/huggingface_asmv2"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset PYTHONHOME PYTHONPATH

# If the interpreter link is stale, diagnostics can use the base interpreter.
if [[ ! -x "$PYTHON" && ( "${1:-}" == --diagnostic-limit || "${1:-}" == --plan-only ) ]]; then
    ASM_PYTHON_BASE="$ASM_DATA_HOME/miniconda3/envs/pytorch2.3.1"
    PYTHON="$ASM_PYTHON_BASE/bin/python3.10"
    PYTHON_FLAGS=(-S)
    export PYTHONHOME="$ASM_PYTHON_BASE"
    export PYTHONPATH="$PROJECT_ROOT/.venvs/asmv2/lib/python3.10/site-packages:$ASM_PYTHON_BASE/lib/python3.10/site-packages"
fi
source "$SCRIPT_DIR/common.sh"
exec "$PYTHON" -u "${PYTHON_FLAGS[@]}" "$PROJECT_ROOT/scripts/evaluate_asmv2_rgb_efficiency.py" --output "$TASK_OUTPUT" "$@"
