#!/usr/bin/env bash
# Latest author-REC GroundingGPT, frozen raw RGB+T, single GPU.
set -Eeuo pipefail
MODEL=groundinggpt
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/groundinggpt_t_zenith/bin/python}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/groundinggpt/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_HOME PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HOME="$PROJECT_ROOT/checkpoints/groundinggpt-aux/t_zenith/hf"
export TORCH_HOME="$PROJECT_ROOT/checkpoints/groundinggpt-aux/t_zenith/torch"
export GROUNDINGGPT_IMAGEBIND_CHECKPOINT="$PROJECT_ROOT/checkpoints/groundinggpt-aux/imagebind_huge.pth"
export TMPDIR="$PROJECT_ROOT/runs/task_tmp/groundinggpt_rgbt"
unset PYTHONHOME PYTHONPATH
if [[ "${1:-}" == --plan-only ]];then
    echo "model=$MODEL modality=RGB-T gpus=1 single_process=1 output=$TASK_OUTPUT CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    printf '%q ' "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_groundinggpt_rgbt_zenith.py" --output "$TASK_OUTPUT"
    printf '\n'
    exit 0
fi
mkdir -p "$TMPDIR"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
echo 'modality=RGB-T fusion=raw_A+B single_process=1; native latest author REC task and generation'
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_groundinggpt_rgbt_zenith.py" --output "$TASK_OUTPUT" "$@"
