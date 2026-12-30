#!/usr/bin/env bash
# RGB, batch=1, one GPU.
set -Eeuo pipefail
MODEL=glm46v_nothinking
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
NONTHINKING_HOME="${NONTHINKING_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
NONTHINKING_PYTHON_BASE="${NONTHINKING_PYTHON_BASE:-$NONTHINKING_HOME/miniconda3/envs/GroundingAnything}"
PYTHON="$NONTHINKING_PYTHON_BASE/bin/python3.12"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
export PROJECT_ROOT NONTHINKING_HOME NONTHINKING_PYTHON_BASE
export PYTHONHOME="$NONTHINKING_PYTHON_BASE"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="${HF_HOME:-$NONTHINKING_HOME/.cache/huggingface_glm46v_nothinking}"
unset PYTHONPATH
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
RESUME_ARGS=()
[[ -f "$TASK_OUTPUT/protocol.json" ]] && RESUME_ARGS+=(--resume)
"$PYTHON" -u -S "$PROJECT_ROOT/scripts/nonthinking_single_bootstrap.py" \
    --method glm46v --output "$TASK_OUTPUT" \
    --data-root "$NONTHINKING_HOME/RGBTGrounding/dataset_and_pretrain_model/datasets/VG/image_data" \
    --split-root "$NONTHINKING_HOME/RGBTGrounding/dataset_and_pretrain_model/datasets/VG/ref_data_shuffled" \
    "${RESUME_ARGS[@]}" "$@"
