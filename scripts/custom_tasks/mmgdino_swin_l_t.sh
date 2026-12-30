#!/usr/bin/env bash
BENCH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCH_WORKSPACE="$(cd -- "$BENCH_ROOT/../.." && pwd -P)"
set -Eeuo pipefail
MODEL=mmgdino_swin_l
PROJECT_ROOT="${PROJECT_ROOT:-${BENCH_ROOT}}"
PYTHON="${PYTHON:-${BENCH_WORKSPACE}/miniconda3/envs/GroundingDINO/bin/python}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/mmgdino_swin_l/$TASK_RUN_ID}"
export TMPDIR="${GROUNDINGDINO_TMPDIR:-$PROJECT_ROOT/runs/task_tmp/mmgdino_swin_l_t}"
export TMP="$TMPDIR" TEMP="$TMPDIR" PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset PYTHONHOME
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT"; exit 2; }
"$PYTHON" -u scripts/evaluate_mmgdino_thermal.py --variant swin-l --output "$TASK_OUTPUT" --splits train val test testA testB testC "$@"
if [[ " $* " != *" --check-only "* ]]; then
    "$PYTHON" scripts/verify_mmgdino.py "$TASK_OUTPUT"
    echo "Completed: $TASK_OUTPUT/metrics.json"
fi
