#!/usr/bin/env bash
BENCH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCH_WORKSPACE="$(cd -- "$BENCH_ROOT/../.." && pwd -P)"
set -Eeuo pipefail
MODEL=mmgdino_swin_l
PYTHON="${PYTHON:-${BENCH_WORKSPACE}/miniconda3/envs/GroundingDINO/bin/python}"
export TMPDIR="${GROUNDINGDINO_TMPDIR:-${HOME}/.tmp/dino_l}"
export TMP="$TMPDIR" TEMP="$TMPDIR"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-${BENCH_ROOT}/runs/custom_official_rgb/mmgdino_swin_l/$TASK_RUN_ID}"
mkdir -p "$TMPDIR" "$(dirname "$TASK_OUTPUT")"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
"$PYTHON" -u scripts/evaluate_mmgdino.py --variant swin-l --output "$TASK_OUTPUT" --splits train val test testA testB testC "$@"
"$PYTHON" scripts/verify_mmgdino.py "$TASK_OUTPUT"
echo "Completed: $TASK_OUTPUT/metrics.json"
