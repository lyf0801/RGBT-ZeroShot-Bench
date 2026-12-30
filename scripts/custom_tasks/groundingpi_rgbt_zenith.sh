#!/usr/bin/env bash
# Official native reference Engine, frozen projected RGB+T, single GPU.
set -Eeuo pipefail
MODEL=groundingpi
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/groundingpi_t_zenith/bin/python}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/groundingpi/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_HOME PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONHOME PYTHONPATH
export PYTHONPATH="$PROJECT_ROOT/vendor/GroundingPI/vendor/transformers/src:$PROJECT_ROOT/vendor/GroundingPI:$PROJECT_ROOT/scripts:$PROJECT_ROOT"
export PATH="$(dirname "$PYTHON"):$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false IMAGE_MAX_TOKEN_NUM=512
export HF_HOME="$ZENITH_HOME/.cache/huggingface_groundingpi_rgbt"
export XDG_CACHE_HOME="$ZENITH_HOME/.cache/groundingpi_rgbt"
export TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TMPDIR="$ZENITH_HOME/.tmp/groundingpi_rgbt"
export TMP="$TMPDIR" TEMP="$TMPDIR"
if [[ "${1:-}" == --plan-only ]];then
    echo "model=$MODEL modality=RGB-T gpus=1 single_process=1 output=$TASK_OUTPUT CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    printf '%q ' "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_groundingpi_rgbt_zenith.py" --output "$TASK_OUTPUT"
    printf '\n'
    exit 0
fi
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
echo 'modality=RGB-T fusion=raw_A+B single_process=1; native reference Engine / bundled Transformers / BF16 SDPA nonthinking'
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_groundingpi_rgbt_zenith.py" --output "$TASK_OUTPUT" "$@"
