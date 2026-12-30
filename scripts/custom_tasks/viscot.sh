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
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
RESUME_ARGS=()
if [[ -f "$TASK_OUTPUT/protocol.json" ]]; then
  RESUME_ARGS+=(--resume)
fi
"$PYTHON" -u scripts/evaluate_viscot.py --output "$TASK_OUTPUT" "${RESUME_ARGS[@]}" "$@"
