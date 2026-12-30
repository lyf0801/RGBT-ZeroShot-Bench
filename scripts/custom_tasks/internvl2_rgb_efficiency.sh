#!/usr/bin/env bash
# InternVL2-8B RGB efficiency using the accepted RGB runtime.
set -Eeuo pipefail
MODEL=internvl2_rgb_efficiency
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
DATA_HOME="${DATA_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/internvl25/bin/python}"
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/internvl2/$TASK_RUN_ID}"
export PROJECT_ROOT DATA_HOME PYTHON TASK_OUTPUT PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$DATA_HOME/.cache/huggingface_internvl2_efficiency}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$DATA_HOME/.cache/internvl2_efficiency}"
export TMPDIR="${TMPDIR:-$DATA_HOME/.tmp/internvl2_efficiency}"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export PYTHONPATH="$PROJECT_ROOT/.venvs/internvl2_flash/site-packages:$PROJECT_ROOT/scripts:$PROJECT_ROOT"
unset PYTHONHOME
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR"
source "$SCRIPT_DIR/common.sh"
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_internvl2_rgb_efficiency.py" --output "$TASK_OUTPUT" "$@"
