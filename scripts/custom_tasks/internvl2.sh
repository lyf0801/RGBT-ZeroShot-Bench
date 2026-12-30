#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=internvl2
INTERNVL2_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$INTERNVL2_SCRIPT_DIR/../.." && pwd)}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/internvl25/bin/python}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
export HF_HOME="${HF_HOME:-$PROJECT_ROOT/runs/task_cache/internvl2/huggingface}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$PROJECT_ROOT/.venvs/internvl2_flash/site-packages${PYTHONPATH:+:$PYTHONPATH}"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
"$PYTHON" -u scripts/setup_internvl2_flash.py --output "$TASK_OUTPUT"
RESUME_ARGS=()
[[ -f "$TASK_OUTPUT/protocol.json" ]] && RESUME_ARGS+=(--resume)
"$PYTHON" -u scripts/evaluate_internvl2.py --output "$TASK_OUTPUT" "${RESUME_ARGS[@]}" "$@"
