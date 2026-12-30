#!/usr/bin/env bash
BENCH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
set -Eeuo pipefail
MODEL=oneref
PYTHON="${PYTHON:-${BENCH_ROOT}/.venvs/visionllmv2/bin/python}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-${BENCH_ROOT}/runs/custom_official_rgb/oneref/$TASK_RUN_ID}"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
export PYTHONPATH="${BENCH_ROOT}/vendor/OneRef:${PYTHONPATH:-}"
"$PYTHON" -u scripts/evaluate_oneref.py --output "$TASK_OUTPUT" "$@"
