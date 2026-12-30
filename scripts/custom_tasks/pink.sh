#!/usr/bin/env bash
BENCH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
set -Eeuo pipefail
MODEL=pink
PROJECT_ROOT="${PROJECT_ROOT:-${BENCH_ROOT}}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/pink/bin/python}"
export PATH="$(dirname "$PYTHON"):$PATH"
export TMPDIR=${HOME}/.tmp/pink TMP=${HOME}/.tmp/pink TEMP=${HOME}/.tmp/pink
export HF_HOME=${HOME}/.cache/huggingface_pink XDG_CACHE_HOME=${HOME}/.cache/pink
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
"$PYTHON" -u scripts/evaluate_pink.py --output "$TASK_OUTPUT" "$@"
for arg in "$@"; do [[ "$arg" == --check-only ]] && exit 0; done
"$PYTHON" scripts/verify_mllm_zero_shot.py "$TASK_OUTPUT"
echo "Completed: $TASK_OUTPUT/metrics.json"
