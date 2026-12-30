#!/usr/bin/env bash
# HiVG-L RGB efficiency using the accepted dedicated RGB environment.
set -Eeuo pipefail
MODEL=hivg_rgb_efficiency
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/visionllmv2/bin/python}"
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/hivg/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_HOME PYTHON PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TMPDIR="${TMPDIR:-$ZENITH_HOME/.tmp/hivg_efficiency}"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export HF_HOME="$ZENITH_HOME/.cache/huggingface_hivg"
export XDG_CACHE_HOME="$ZENITH_HOME/.cache/hivg"
export TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
unset PYTHONHOME PYTHONPATH
export PYTHONPATH="$PROJECT_ROOT/vendor/HiVG:$PROJECT_ROOT/scripts:$PROJECT_ROOT"
mkdir -p "$TMPDIR" "$HF_HOME" "$XDG_CACHE_HOME" "$TORCHINDUCTOR_CACHE_DIR"
source "$SCRIPT_DIR/common.sh"
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_hivg_rgb_efficiency.py" --output "$TASK_OUTPUT" "$@"
