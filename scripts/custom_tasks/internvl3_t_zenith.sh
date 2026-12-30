#!/usr/bin/env bash
# Single-GPU thermal REC entry for the official InternVL3-8B checkpoint.
set -Eeuo pipefail
MODEL=internvl3
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
if [[ ! -x "${PYTHON:-}" ]]; then
    PYTHON=""
    for candidate in \
        "$PROJECT_ROOT/.venvs/internvl3_t_zenith/bin/python" \
        "$PROJECT_ROOT/.venvs/internvl35_t_zenith/bin/python" \
        "$ZENITH_HOME/miniconda3/envs/GroundingAnything/bin/python3.12"; do
        if [[ -x "$candidate" ]]; then PYTHON="$candidate"; break; fi
    done
fi
: "${PYTHON:?No usable InternVL3 Python interpreter found}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/internvl3/$TASK_RUN_ID}"
unset PYTHONHOME
export PROJECT_ROOT ZENITH_HOME PYTHONNOUSERSITE=1 PYTHONPATH="$PROJECT_ROOT"
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_internvl3_t}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ZENITH_HOME/.cache/internvl3_t}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/internvl3_t/$TASK_RUN_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR"
source "$SCRIPT_DIR/common.sh"
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_internvl3_thermal_zenith.py" --output "$TASK_OUTPUT" --resume "$@"
