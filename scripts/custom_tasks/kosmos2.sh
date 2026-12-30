#!/usr/bin/env bash
BENCH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
set -Eeuo pipefail
MODEL=kosmos2
PROJECT_ROOT="${PROJECT_ROOT:-${BENCH_ROOT}}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/kosmos2/bin/python}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface_kosmos2}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
RESUME_ARGS=()
[[ -f "$TASK_OUTPUT/protocol.json" ]] && RESUME_ARGS+=(--resume)
"$PYTHON" -u scripts/evaluate_kosmos2.py --output "$TASK_OUTPUT" "${RESUME_ARGS[@]}" "$@"
