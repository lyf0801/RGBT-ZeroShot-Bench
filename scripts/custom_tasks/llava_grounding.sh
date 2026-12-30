#!/usr/bin/env bash
BENCH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
set -Eeuo pipefail
MODEL=llava_grounding
PROJECT_ROOT="${PROJECT_ROOT:-${BENCH_ROOT}}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/visionllmv2/bin/python}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
export PYTHONPATH="$PROJECT_ROOT/vendor/LLaVA-Grounding:$PROJECT_ROOT/.venvs/visionllmv2/lib/python3.10/site-packages:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface_llava_grounding}"
export TORCH_HOME="${TORCH_HOME:-$PROJECT_ROOT/checkpoints/llava-grounding-torch}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${HOME}/.cache/torch_llava_grounding}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
RESUME_ARGS=()
[[ -f "$TASK_OUTPUT/protocol.json" ]] && RESUME_ARGS+=(--resume)
"$PYTHON" -u scripts/evaluate_llava_grounding.py --output "$TASK_OUTPUT" "${RESUME_ARGS[@]}" "$@"
