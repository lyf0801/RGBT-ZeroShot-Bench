#!/usr/bin/env bash
BENCH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
set -Eeuo pipefail
MODEL=vpp_llava
PROJECT_ROOT="${PROJECT_ROOT:-${BENCH_ROOT}}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/vpp_llava/bin/python}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/vpp_llava/$TASK_RUN_ID}"
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface_vpp_llava}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
unset PYTHONHOME
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
RESUME_ARGS=()
[[ -f "$TASK_OUTPUT/protocol.json" ]] && RESUME_ARGS+=(--resume)
"$PYTHON" -u scripts/evaluate_vpp_llava_thermal.py --output "$TASK_OUTPUT" "${RESUME_ARGS[@]}" "$@"
