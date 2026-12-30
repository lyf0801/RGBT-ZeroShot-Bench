#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd -- "$PROJECT_ROOT/../.." && pwd)}"
MODEL=vpp_llava
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/vpp_llava/bin/python}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/$MODEL/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_PROJECT_ROOT="$PROJECT_ROOT" ZENITH_DATA_HOME="$ZENITH_HOME"
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_vpp_llava}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
unset PYTHONHOME
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
RESUME_ARGS=()
[[ -f "$TASK_OUTPUT/protocol.json" ]] && RESUME_ARGS+=(--resume)
"$PYTHON" -u scripts/evaluate_vpp_llava_rgbt.py --output "$TASK_OUTPUT" "${RESUME_ARGS[@]}" "$@"
