#!/usr/bin/env bash
BENCH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
set -Eeuo pipefail
MODEL=visionllmv2
PROJECT_ROOT="${PROJECT_ROOT:-${BENCH_ROOT}}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/visionllmv2/bin/python}"
export PATH="$(dirname "$PYTHON"):$PATH"
export TMPDIR=${HOME}/.tmp/visionllmv2 TMP=${HOME}/.tmp/visionllmv2 TEMP=${HOME}/.tmp/visionllmv2
export HF_HOME=${HOME}/.cache/huggingface_visionllmv2 XDG_CACHE_HOME=${HOME}/.cache/visionllmv2
export TORCH_EXTENSIONS_DIR=${HOME}/.cache/torch_visionllmv2
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VISIONLLMV2_GROUNDING_ONLY=1 CUDA_HOME=/usr/local/cuda-12.1 MAX_JOBS=4
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TORCH_EXTENSIONS_DIR"
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
"$PYTHON" -u scripts/evaluate_visionllmv2.py --output "$TASK_OUTPUT" "$@"
for arg in "$@"; do [[ "$arg" == --check-only ]] && exit 0; done
"$PYTHON" scripts/verify_mllm_zero_shot.py "$TASK_OUTPUT"
echo "Completed: $TASK_OUTPUT/metrics.json"
