#!/usr/bin/env bash
BENCH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
set -Eeuo pipefail
MODEL=chatrex_rgb_efficiency
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/chatrex/bin/python}"
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
if [[ "${1:-}" == --diagnostic-limit || "${1:-}" == --plan-only ]]; then
    TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_diagnostics/chatrex/$TASK_RUN_ID}"
else
    TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/chatrex/$TASK_RUN_ID}"
fi
export PROJECT_ROOT PYTHON TASK_OUTPUT
export PATH="$(dirname "$PYTHON"):$PATH"
export TMPDIR="${TMPDIR:-${HOME}/.tmp/chatrex}"
export TMP="${TMP:-$TMPDIR}" TEMP="${TEMP:-$TMPDIR}"
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface_chatrex}"
export HF_MODULES_CACHE="${HF_MODULES_CACHE:-$HF_HOME/modules}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${HOME}/.cache/chatrex}"
export TORCH_HOME="${TORCH_HOME:-$XDG_CACHE_HOME/torch}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$XDG_CACHE_HOME/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$XDG_CACHE_HOME/torchinductor}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$XDG_CACHE_HOME/cuda}"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PYTHON_FLAGS=()
ENTRY="$PROJECT_ROOT/scripts/evaluate_chatrex_rgb_efficiency.py"
# Only diagnostics can fall back to a relocated interpreter.
if [[ ! -x "$PYTHON" && ( "${1:-}" == --diagnostic-limit || "${1:-}" == --plan-only ) ]]; then
    BASE="$(cd "$PROJECT_ROOT/../.." && pwd)/miniconda3/envs/GroundingAnything"
    PYTHON="$BASE/bin/python3.12"
    PYTHON_FLAGS=(-S)
    ENTRY="$PROJECT_ROOT/scripts/chatrex_rgb_efficiency_bootstrap.py"
    export PYTHONHOME="$BASE"
    unset PYTHONPATH
fi
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR" "$(dirname "$TASK_OUTPUT")"
if [[ "${1:-}" == --plan-only || "${1:-}" == --diagnostic-limit ]]; then
    exec "$PYTHON" -u "${PYTHON_FLAGS[@]}" "$ENTRY" --output "$TASK_OUTPUT" "$@"
fi
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    exec "$PYTHON" -u "${PYTHON_FLAGS[@]}" "$ENTRY" --help
fi
if (( $# )); then
    echo 'Usage: bash scripts/custom_tasks/chatrex_rgb_efficiency.sh [--plan-only|--diagnostic-limit 1..20]' >&2
    exit 2
fi
exec "$PYTHON" -u "$ENTRY" --output "$TASK_OUTPUT"
