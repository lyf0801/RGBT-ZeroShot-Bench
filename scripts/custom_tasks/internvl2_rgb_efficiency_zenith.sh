#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
MODEL=internvl2_rgb_efficiency
PYTHON="$ZENITH_HOME/miniconda3/envs/GroundingAnything/bin/python3.12"
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/internvl2/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_HOME PYTHON TASK_OUTPUT MODEL PYTHONHOME="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_internvl2_efficiency}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ZENITH_HOME/.cache/internvl2_efficiency}"
TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/internvl2_rgb_efficiency/$TASK_RUN_ID}"
export TMPDIR
export TMP="$TMPDIR" TEMP="$TMPDIR"
export PYTHONPATH="$PROJECT_ROOT/.venvs/internvl_rgb_accel111:$PROJECT_ROOT/.venvs/internvl25/lib/python3.12/site-packages:$PROJECT_ROOT/.venvs/internvl35_t_zenith/lib/python3.12/site-packages:$PROJECT_ROOT/.venvs/internvl2_flash/site-packages:$PROJECT_ROOT/.venvs/egm/lib/python3.12/site-packages:$PROJECT_ROOT/scripts:$PROJECT_ROOT"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR" "$(dirname -- "$TASK_OUTPUT")"
[[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON" >&2; exit 2; }
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
source "$SCRIPT_DIR/common.sh"
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_internvl2_rgb_efficiency.py" --output "$TASK_OUTPUT" "$@"
