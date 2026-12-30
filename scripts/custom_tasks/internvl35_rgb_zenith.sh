#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
MODEL=internvl35
PYTHON="${PYTHON:-$ZENITH_HOME/miniconda3/envs/GroundingAnything/bin/python3.12}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgb/internvl35/$TASK_RUN_ID}"
export PROJECT_ROOT PYTHON TASK_OUTPUT MODEL PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PROJECT_ROOT/.venvs/egm/lib/python3.12/site-packages:$PROJECT_ROOT/scripts:$PROJECT_ROOT"
export HF_HOME="${HF_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)/.cache/huggingface_internvl35}"
TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/internvl35_rgb/$TASK_RUN_ID}"
export TMPDIR
export TMP="$TMPDIR" TEMP="$TMPDIR"
unset PYTHONHOME
mkdir -p "$HF_HOME" "$TMPDIR"
source "$SCRIPT_DIR/common.sh"
[[ -x "$PYTHON" ]] || { echo "Missing InternVL3.5 interpreter: $PYTHON" >&2; exit 2; }
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_internvl35.py" --output "$TASK_OUTPUT" "$@"
