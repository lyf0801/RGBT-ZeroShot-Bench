#!/usr/bin/env bash
BENCH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
set -Eeuo pipefail
MODEL=asmv2
PYTHON="${PYTHON:-${BENCH_ROOT}/.venvs/asmv2/bin/python}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-${BENCH_ROOT}/runs/custom_official_rgb/asmv2/$TASK_RUN_ID}"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
export HF_HOME=${HOME}/.cache/huggingface_asmv2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$PYTHON" -u scripts/evaluate_asmv2.py --output "$TASK_OUTPUT" --resume "$@"
