#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
MODEL=keye15_rgb_efficiency
BASE="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
PYTHON="$BASE/bin/python3.12"
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/keye15/$TASK_RUN_ID}"

export PROJECT_ROOT ZENITH_HOME PYTHON TASK_OUTPUT MODEL PYTHONHOME="$BASE"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_keye15_efficiency}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ZENITH_HOME/.cache/keye15_efficiency}"
export TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/keye15_rgb_efficiency/$TASK_RUN_ID}"
export TMPDIR
export TMP="$TMPDIR" TEMP="$TMPDIR"
unset PYTHONPATH
export PYTHONPATH="$PROJECT_ROOT/.venvs/keye15_zenith/runtime:$PROJECT_ROOT/.venvs/regionreasoner_zenith/runtime:$PROJECT_ROOT/.venvs/egm/lib/python3.12/site-packages:$PROJECT_ROOT/scripts:$PROJECT_ROOT"

mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR" "$(dirname -- "$TASK_OUTPUT")"
[[ -x "$PYTHON" ]] || { echo "Missing Keye interpreter: $PYTHON" >&2; exit 2; }
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
source "$SCRIPT_DIR/common.sh"
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_keye15_rgb_efficiency.py" --output "$TASK_OUTPUT" "$@"
