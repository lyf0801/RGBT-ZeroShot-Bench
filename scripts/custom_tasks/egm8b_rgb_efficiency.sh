#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=egm8b_rgb_efficiency
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
DATA_HOME="$(cd -- "$PROJECT_ROOT/../.." && pwd)"
PYTHON="$PROJECT_ROOT/.venvs/egm/bin/python"
# The diagnostic fallback uses the same EGM packages.
if [[ ! -x "$PYTHON" && ( "${1:-}" == --diagnostic-limit || "${1:-}" == --plan-only ) ]]; then
    PYTHON="$PROJECT_ROOT/.venvs/egm_t_zenith/bin/python"
fi
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
default_output="$PROJECT_ROOT/runs/efficiency_rgb/egm8b/$TASK_RUN_ID"
if [[ "${1:-}" == --diagnostic-limit || "${1:-}" == --plan-only ]]; then
    default_output="$PROJECT_ROOT/runs/efficiency_diagnostics/egm8b/$TASK_RUN_ID"
fi
TASK_OUTPUT="${TASK_OUTPUT:-$default_output}"
export PROJECT_ROOT PYTHON TASK_OUTPUT PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PATH="$(dirname "$PYTHON"):$PATH"
export TMPDIR="$DATA_HOME/.tmp/egm" TMP="$DATA_HOME/.tmp/egm" TEMP="$DATA_HOME/.tmp/egm"
export HF_HOME="$DATA_HOME/.cache/huggingface_egm"
export XDG_CACHE_HOME="${EGM_CACHE_HOME:-$DATA_HOME/.cache/egm}"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export FLASHINFER_WORKSPACE_BASE="$XDG_CACHE_HOME/flashinfer"
export NO_PROXY="127.0.0.1,localhost,0.0.0.0,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset PYTHONHOME PYTHONPATH
source "$SCRIPT_DIR/common.sh"
mkdir -p "$HF_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$FLASHINFER_WORKSPACE_BASE"
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_egm8b_rgb_efficiency.py" --output "$TASK_OUTPUT" "$@"
