#!/usr/bin/env bash
# Artemis BF16 RGB inference in one model session.
set -Eeuo pipefail
MODEL=artemis_rgb_efficiency
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
ZENITH_PYTHON_BASE="${ZENITH_PYTHON_BASE:-$ZENITH_HOME/miniconda3/envs/GroundingAnything}"
PYTHON="$ZENITH_PYTHON_BASE/bin/python3.12"
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
if [[ "${1:-}" == --diagnostic-limit ]]; then
  TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_diagnostics/artemis/$TASK_RUN_ID}"
else
  TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/artemis/$TASK_RUN_ID}"
fi
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_artemis_zenith}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
export PYTHONHOME="$ZENITH_PYTHON_BASE"
unset PYTHONPATH
export TORCH_HOME="${TORCH_HOME:-$ZENITH_HOME/.cache/torch_artemis_zenith}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$ZENITH_HOME/.cache/cuda_artemis_zenith}"
export ZENITH_PROJECT_ROOT="$PROJECT_ROOT" ZENITH_DATA_HOME="$ZENITH_HOME"
mkdir -p "$TORCH_HOME" "$CUDA_CACHE_PATH" "$(dirname "$TASK_OUTPUT")"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
ENTRY="$PROJECT_ROOT/scripts/artemis_rgb_efficiency_bootstrap.py"
echo "Efficiency workload: Artemis-3B RGB FLIR/test=2104; train warmup=20; BF16; batch=1; GMACs only FLIR/test index0"
if [[ "${1:-}" == --plan-only ]]; then
  shift
  exec "$PYTHON" -u -S "$ENTRY" --output "$TASK_OUTPUT" --phase plan "$@"
fi
if [[ "${1:-}" == --diagnostic-limit ]]; then
  exec "$PYTHON" -u -S "$ENTRY" --output "$TASK_OUTPUT" --phase all "$@"
fi
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    exec "$PYTHON" -u -S "$ENTRY" --help
fi
if (( $# )); then
  echo 'Usage: bash scripts/custom_tasks/artemis_rgb_efficiency.sh [--plan-only]' >&2
  exit 2
fi
exec "$PYTHON" -u -S "$ENTRY" --output "$TASK_OUTPUT" --phase all
