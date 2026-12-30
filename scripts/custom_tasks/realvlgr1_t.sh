#!/usr/bin/env bash
BENCH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
set -Eeuo pipefail
MODEL=realvlgr1
PROJECT_ROOT="${PROJECT_ROOT:-${BENCH_ROOT}}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/realvlgr1/bin/python}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/realvlgr1/$TASK_RUN_ID}"
unset PYTHONHOME
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface_realvlgr1}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$PROJECT_ROOT" TOKENIZERS_PARALLELISM=false
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT"; exit 2; }
"$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_realvlgr1_thermal.py" --output "$TASK_OUTPUT" --resume "$@"
for arg in "$@"; do [[ "$arg" == --check-only ]] && exit 0; done
"$PYTHON" "$PROJECT_ROOT/scripts/verify_mllm_zero_shot.py" "$TASK_OUTPUT"
