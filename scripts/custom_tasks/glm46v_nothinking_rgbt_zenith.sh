#!/usr/bin/env bash
# One GPU/process, current GLM non-thinking REC + visual raw A+B.
set -Eeuo pipefail
MODEL=glm46v_nothinking
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
GLM46V_DATA_HOME="${GLM46V_DATA_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
GLM46V_PYTHON_BASE="$GLM46V_DATA_HOME/miniconda3/envs/GroundingAnything"
PYTHON="$GLM46V_PYTHON_BASE/bin/python3.12"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/glm46v_nothinking/$TASK_RUN_ID}"
export PROJECT_ROOT GLM46V_DATA_HOME GLM46V_PYTHON_BASE
export PYTHONHOME="$GLM46V_PYTHON_BASE" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HOME="$GLM46V_DATA_HOME/.cache/huggingface_glm46v_rgbt"
export CUDA_CACHE_PATH="$GLM46V_DATA_HOME/.cache/cuda_glm46v_rgbt"
export TMPDIR="$GLM46V_DATA_HOME/.tmp/glm46v_rgbt_$$"
unset PYTHONPATH
if [[ "${1:-}" == --plan-only ]]; then
    echo "model=$MODEL modality=RGB-T gpus=1 single_process=1 output=$TASK_OUTPUT CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    printf '%q ' "$PYTHON" -u -S "$PROJECT_ROOT/scripts/glm46v_nothinking_rgbt_bootstrap_zenith.py" --output "$TASK_OUTPUT"
    printf '\n'
    exit 0
fi
mkdir -p "$HF_HOME" "$CUDA_CACHE_PATH" "$TMPDIR"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
echo 'modality=RGB-T fusion=raw_A+B precision=BF16 thinking=disabled single_process=1; no DDP or inter-GPU communication'
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/glm46v_nothinking_rgbt_bootstrap_zenith.py" --output "$TASK_OUTPUT" "$@"
