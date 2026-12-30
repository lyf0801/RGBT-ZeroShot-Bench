#!/usr/bin/env bash
BENCH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
# Shared output, logging and interpreter checks for native launchers.
set -Eeuo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${BENCH_ROOT}}"
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgb/$MODEL/$TASK_RUN_ID}"
mkdir -p "$(dirname "$TASK_OUTPUT")"
exec > >(tee -a "${TASK_OUTPUT}.log") 2>&1
cd "$PROJECT_ROOT"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
# Preserve the scheduler's GPU allocation; inside a task use logical cuda:0.
export TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/$MODEL/$TASK_RUN_ID}"
mkdir -p "$TMPDIR"
[[ -x "$PYTHON" ]] || { echo "Missing interpreter: $PYTHON. Mount its environment or set PYTHON."; exit 2; }
echo "model=$MODEL output=$TASK_OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-scheduler default}"
