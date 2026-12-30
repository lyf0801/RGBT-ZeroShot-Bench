#!/usr/bin/env bash
BENCH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
set -Eeuo pipefail
MODEL=visionllmv2
PROJECT_ROOT="${PROJECT_ROOT:-${BENCH_ROOT}}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/visionllmv2/bin/python}"
export PYTHONPATH="$PROJECT_ROOT/.venvs/visionllmv2_t_deps:$PROJECT_ROOT/vendor/VisionLLM/VisionLLMv2:$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$(dirname "$PYTHON"):$PATH"
export TMPDIR="${TMPDIR:-${HOME}/.tmp/visionllmv2_rgbt}"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface_visionllmv2}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${HOME}/.cache/visionllmv2}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${HOME}/.cache/torch_visionllmv2}"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VISIONLLMV2_GROUNDING_ONLY=1 CUDA_HOME=/usr/local/cuda-12.1 MAX_JOBS=4
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/visionllmv2/$TASK_RUN_ID}"
export TASK_OUTPUT
unset PYTHONHOME
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TORCH_EXTENSIONS_DIR"
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
"$PYTHON" -u scripts/evaluate_visionllmv2_rgbt.py --output "$TASK_OUTPUT" --resume "$@"
for arg in "$@"; do [[ "$arg" == --check-only ]] && exit 0; done
"$PYTHON" scripts/verify_mllm_zero_shot.py "$TASK_OUTPUT"
echo "Completed: $TASK_OUTPUT/metrics.json"
