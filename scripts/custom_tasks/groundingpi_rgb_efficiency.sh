#!/usr/bin/env bash
# GroundingPI RGB efficiency; same dedicated Python and model runtime.
set -Eeuo pipefail
MODEL=groundingpi_rgb_efficiency
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/groundingpi/bin/python}"
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/groundingpi/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_HOME PYTHON PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export IMAGE_MAX_TOKEN_NUM=512 OMP_NUM_THREADS=4
unset PYTHONHOME PYTHONPATH
export HF_HOME="$ZENITH_HOME/.cache/huggingface_groundingpi"
export XDG_CACHE_HOME="$ZENITH_HOME/.cache/groundingpi"
export TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TMPDIR="$ZENITH_HOME/.tmp/groundingpi"
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TORCHINDUCTOR_CACHE_DIR" "$TMPDIR"
source "$SCRIPT_DIR/common.sh"
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_groundingpi_rgb_efficiency.py" --output "$TASK_OUTPUT" "$@"
