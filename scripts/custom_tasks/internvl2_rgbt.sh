#!/usr/bin/env bash
# Native InternVL RGB+T frozen projected features, single GPU.
set -Eeuo pipefail
MODEL=internvl2
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/internvl25/bin/python}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/internvl2/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_HOME PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONHOME PYTHONPATH
export PYTHONPATH="$PROJECT_ROOT/.venvs/internvl2_flash/site-packages:$PROJECT_ROOT/scripts:$PROJECT_ROOT"
export PATH="$(dirname "$PYTHON"):$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$ZENITH_HOME/.cache/huggingface_internvl2_rgbt"
export XDG_CACHE_HOME="$ZENITH_HOME/.cache/internvl2_rgbt"
export TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TMPDIR="$ZENITH_HOME/.tmp/internvl2_rgbt"
export TMP="$TMPDIR" TEMP="$TMPDIR"
if [[ "${1:-}" == --plan-only ]];then
    echo "model=$MODEL modality=RGB-T gpus=1 single_process=1 output=$TASK_OUTPUT CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    printf '%q ' "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_internvl_rgbt.py" --model-key "$MODEL" --output "$TASK_OUTPUT"
    printf '\n'
    exit 0
fi
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
echo 'modality=RGB-T fusion=raw_A+B single_process=1; native InternVL REC / native BF16 / all dynamic tiles / greedy100'
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_internvl_rgbt.py" --model-key "$MODEL" --output "$TASK_OUTPUT" "$@"
