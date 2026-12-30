#!/usr/bin/env bash
BENCH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
set -Eeuo pipefail
MODEL=viscot
PROJECT_ROOT="${PROJECT_ROOT:-${BENCH_ROOT}}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/visionllmv2/bin/python}"
export PYTHONPATH="$PROJECT_ROOT/vendor/Visual-CoT:$PROJECT_ROOT/.venvs/visionllmv2/lib/python3.10/site-packages:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface_viscot}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$PROJECT_ROOT/checkpoints/hf_cache_viscot}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/viscot/$TASK_RUN_ID}"
unset PYTHONHOME
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
RESUME_ARGS=()
if [[ -f "$TASK_OUTPUT/protocol.json" ]]; then
  RESUME_ARGS+=(--resume)
fi
"$PYTHON" -u scripts/evaluate_viscot_thermal.py --output "$TASK_OUTPUT" "${RESUME_ARGS[@]}" "$@"
