#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
MODEL=jag
PYTHON="${PYTHON:-$ZENITH_HOME/miniconda3/envs/GroundingAnything/bin/python3.12}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgb/jag/$TASK_RUN_ID}"
export PROJECT_ROOT PYTHON TASK_OUTPUT MODEL PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PROJECT_ROOT/.venvs/jag/lib/python3.12/site-packages:$PROJECT_ROOT/scripts:$PROJECT_ROOT"
export HF_HOME="${HF_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)/.cache/huggingface_jag}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)/.cache/jag}"
TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/jag_rgb/$TASK_RUN_ID}"
export TMPDIR
export TMP="$TMPDIR" TEMP="$TMPDIR"
export TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR"
unset PYTHONHOME
source "$SCRIPT_DIR/common.sh"
[[ -x "$PYTHON" ]] || { echo "Missing Jag interpreter: $PYTHON" >&2; exit 2; }
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_jag.py" --output "$TASK_OUTPUT" "$@"
