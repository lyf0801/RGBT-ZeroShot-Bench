#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=griffong_rgb_efficiency
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
DATA_HOME="$(cd -- "$PROJECT_ROOT/../.." && pwd)"
PYTHON="$PROJECT_ROOT/.venvs/griffong/bin/python"
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
default_output="$PROJECT_ROOT/runs/efficiency_rgb/griffong/$TASK_RUN_ID"
unset PYTHONHOME PYTHONPATH GRIFFONG_LOCAL_RELOCATION
if [[ "${1:-}" == --diagnostic-limit || "${1:-}" == --plan-only ]]; then
    default_output="$PROJECT_ROOT/runs/efficiency_diagnostics/griffong/$TASK_RUN_ID"
    if [[ ! -x "$PYTHON" ]]; then
        PYTHON="$PROJECT_ROOT/.venvs/griffong_t_zenith/bin/python"
        export PYTHONPATH="$PROJECT_ROOT/.venvs/griffong/lib/python3.12/site-packages:$PROJECT_ROOT/.venvs/griffong_t_zenith/runtime:$PROJECT_ROOT"
        export GRIFFONG_LOCAL_RELOCATION=1
    fi
fi
TASK_OUTPUT="${TASK_OUTPUT:-$default_output}"
export PROJECT_ROOT PYTHON TASK_OUTPUT PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PATH="$(dirname "$PYTHON"):$PATH"
export TMPDIR="$DATA_HOME/.tmp/griffong" TMP="$DATA_HOME/.tmp/griffong" TEMP="$DATA_HOME/.tmp/griffong"
export HF_HOME="$DATA_HOME/.cache/huggingface_griffong" XDG_CACHE_HOME="$DATA_HOME/.cache/griffong"
export TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
source "$SCRIPT_DIR/common.sh"
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_griffong_rgb_efficiency.py" --output "$TASK_OUTPUT" "$@"
