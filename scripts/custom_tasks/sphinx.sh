#!/usr/bin/env bash
BENCH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
set -Eeuo pipefail
MODEL=sphinx
PROJECT_ROOT="${PROJECT_ROOT:-${BENCH_ROOT}}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/sphinx/bin/python}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgb/$MODEL/$TASK_RUN_ID}"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
export HF_HOME=${HOME}/.cache/huggingface_sphinx
export TORCH_HOME=${HOME}/.cache/torch_sphinx
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$PYTHON" -u scripts/evaluate_sphinx.py --output "$TASK_OUTPUT" --resume "$@"
