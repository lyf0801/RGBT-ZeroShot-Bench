#!/usr/bin/env bash
# Kosmos-2 frozen RGB+T native vision/projector sum, single GPU.
set -Eeuo pipefail
MODEL=kosmos2
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/pytorch2.3.1"
PYTHON="${PYTHON:-$BASE/bin/python3.10}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/kosmos2/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_HOME PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
export PYTHONHOME="$BASE"
export PYTHONPATH="$PROJECT_ROOT/scripts:$PROJECT_ROOT"
export PATH="$(dirname "$PYTHON"):$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$ZENITH_HOME/.cache/huggingface_kosmos2_rgbt"
export XDG_CACHE_HOME="$ZENITH_HOME/.cache/kosmos2_rgbt"
export TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TMPDIR="$ZENITH_HOME/.tmp/kosmos2_rgbt"
export TMP="$TMPDIR" TEMP="$TMPDIR"
if [[ "${1:-}" == --plan-only ]];then
    echo "model=$MODEL modality=RGB-T gpus=1 single_process=1 output=$TASK_OUTPUT CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    printf '%q ' "$PYTHON" -u -S "$PROJECT_ROOT/scripts/kosmos2_rgbt_bootstrap.py" "$PROJECT_ROOT/scripts/evaluate_kosmos2_rgbt.py" --output "$TASK_OUTPUT"
    printf '\n'
    exit 0
fi
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
echo 'modality=RGB-T fusion=raw_A+B single_process=1; original grounding-phrase REC / FP32 TF4.38.2 / full vision+postnorm+normalize+latent-projector raw A+B / greedy128'
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/kosmos2_rgbt_bootstrap.py" "$PROJECT_ROOT/scripts/evaluate_kosmos2_rgbt.py" --output "$TASK_OUTPUT" "$@"
