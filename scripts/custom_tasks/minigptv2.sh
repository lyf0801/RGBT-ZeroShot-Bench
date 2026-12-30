#!/usr/bin/env bash
BENCH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
set -Eeuo pipefail
MODEL=minigptv2
PYTHON="${PYTHON:-${BENCH_ROOT}/.venvs/minigptv2/bin/python}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-${BENCH_ROOT}/runs/custom_official_rgb/minigptv2/$TASK_RUN_ID}"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
export TORCH_HOME="$PROJECT_ROOT/checkpoints/groundinggpt-aux/torch"
export HF_HOME="${HOME}/.cache/huggingface_minigptv2"
"$PYTHON" -u scripts/evaluate_minigptv2.py --output "$TASK_OUTPUT" --resume "$@"
