#!/usr/bin/env bash
# PR1 RGB-T, using the same dedicated venv as T.
set -Eeuo pipefail
MODEL=pr1
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/pr1_t_zenith/bin/python}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/pr1/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_HOME PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONHOME PYTHONPATH
export PYTHONPATH="$PROJECT_ROOT/scripts/pr1_runtime_shims:$PROJECT_ROOT"
export PATH="$(dirname "$PYTHON"):$PROJECT_ROOT/.venvs/egm/bin:$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$ZENITH_HOME/.cache/huggingface_pr1_rgbt"
export XDG_CACHE_HOME="$ZENITH_HOME/.cache/pr1_rgbt"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
source "$PROJECT_ROOT/scripts/custom_tasks/pr1_tmp.sh"
pr1_select_tmpdir "$ZENITH_HOME/.tmp/pr1_rgbt"
if [[ "${1:-}" == --plan-only ]]; then
    echo "model=$MODEL modality=RGB-T gpus=1 single_process=1 output=$TASK_OUTPUT CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    printf '%q ' "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_pr1_rgbt.py" --output "$TASK_OUTPUT"
    printf '\n'
    exit 0
fi
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR"
export VLLM_WORKER_MULTIPROC_METHOD=spawn XFORMERS_IGNORE_FLASH_VERSION_CHECK=1
export VLLM_USE_FLASHINFER_SAMPLER=1
export FLASHINFER_WORKSPACE_BASE="$ZENITH_HOME"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
echo 'modality=RGB-T raw_A+B complete native vLLM Qwen2-VL vision+merger; official PR1 REC/dynamicprocessor; single_process=1'
"$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_pr1_rgbt.py" --output "$TASK_OUTPUT" "$@"
