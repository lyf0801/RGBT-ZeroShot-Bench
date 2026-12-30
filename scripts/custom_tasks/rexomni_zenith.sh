#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=rexomni
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="$(cd "$PROJECT_ROOT/../.." && pwd)"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/locateanything_t_zenith/bin/python}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgb/rexomni/$TASK_RUN_ID}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
unset PYTHONHOME PYTHONPATH
export PYTHONPATH="$PROJECT_ROOT" PYTHONNOUSERSITE=1
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_rexomni}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
source "$SCRIPT_DIR/common.sh"
mkdir -p "$HF_HOME"
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
"$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_rexomni_verbatim.py" --modality rgb --output "$TASK_OUTPUT" --resume "$@"
for arg in "$@"; do [[ "$arg" == --check-only ]] && exit 0; done
"$PYTHON" "$PROJECT_ROOT/scripts/verify_mllm_zero_shot.py" "$TASK_OUTPUT"
echo "Completed: $TASK_OUTPUT/metrics.json"
