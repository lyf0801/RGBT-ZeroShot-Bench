#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
MODEL=kosmos2_rgb_efficiency
PYTHON="${PYTHON:-$ZENITH_HOME/miniconda3/envs/pytorch2.3.1/bin/python3.10}"
KOSMOS_SITE="$PROJECT_ROOT/.venvs/kosmos2/lib/python3.10/site-packages"
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/kosmos2/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_HOME PYTHON TASK_OUTPUT MODEL PYTHONHOME="$(dirname "$(dirname "$PYTHON")")"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_kosmos2_efficiency}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ZENITH_HOME/.cache/kosmos2_efficiency}"
TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/kosmos2_rgb_efficiency/$TASK_RUN_ID}"
export TMPDIR
export TMP="$TMPDIR" TEMP="$TMPDIR"
export PYTHONPATH="$KOSMOS_SITE:$PROJECT_ROOT/scripts:$PROJECT_ROOT"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR" "$(dirname -- "$TASK_OUTPUT")"
[[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON" >&2; exit 2; }
[[ -d "$KOSMOS_SITE" ]] || { echo "Missing Kosmos site-packages: $KOSMOS_SITE" >&2; exit 2; }
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
source "$SCRIPT_DIR/common.sh"
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_kosmos2_rgb_efficiency.py" --output "$TASK_OUTPUT" "$@"
