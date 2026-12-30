#!/usr/bin/env bash
BENCH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
set -Eeuo pipefail
MODEL=jag
PROJECT_ROOT="${PROJECT_ROOT:-${BENCH_ROOT}}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/jag/bin/python}"
export PATH="$(dirname "$PYTHON"):$PATH"
export TMPDIR=${HOME}/.tmp/jag TMP=${HOME}/.tmp/jag TEMP=${HOME}/.tmp/jag
export HF_HOME=${HOME}/.cache/huggingface_jag
export XDG_CACHE_HOME=${HOME}/.cache/jag
export TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/jag/$TASK_RUN_ID}"
unset PYTHONHOME
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME"
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
"$PYTHON" -u scripts/evaluate_jag_thermal.py --output "$TASK_OUTPUT" --resume "$@"
for arg in "$@"; do [[ "$arg" == --check-only ]] && exit 0; done
"$PYTHON" scripts/verify_mllm_zero_shot.py "$TASK_OUTPUT"
echo "Completed: $TASK_OUTPUT/metrics.json"
