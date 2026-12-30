#!/usr/bin/env bash
# Native DLM service TP1; one GPU, RGB+T feature sum.
set -Eeuo pipefail
MODEL=groundanything
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON="$ZENITH_HOME/miniconda3/envs/GroundingAnything/bin/python3.12"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/groundanything/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_HOME
export PYTHONHOME="$ZENITH_HOME/miniconda3/envs/GroundingAnything" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PATH="$(dirname "$PYTHON"):$PATH"
export PYTHONPATH="$PROJECT_ROOT/scripts:$PROJECT_ROOT:$PROJECT_ROOT/vendor/GroundAnything"
export HF_HOME="$ZENITH_HOME/.cache/huggingface_groundanything_rgbt"
export XDG_CACHE_HOME="$ZENITH_HOME/.cache/groundanything_rgbt"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" FLASHINFER_WORKSPACE_BASE="$XDG_CACHE_HOME/flashinfer"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}" no_proxy="127.0.0.1,localhost,${no_proxy:-}"
export TMPDIR="$ZENITH_HOME/.tmp/ga_rgbt_$$" TMP="$ZENITH_HOME/.tmp/ga_rgbt_$$" TEMP="$ZENITH_HOME/.tmp/ga_rgbt_$$"
if [[ "${1:-}" == --plan-only ]]; then
 echo "model=$MODEL modality=RGB-T gpus=1 native_SGLang_DLM output=$TASK_OUTPUT CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
 printf '%q ' "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_groundanything_rgbt_zenith.py" --output "$TASK_OUTPUT"
 printf '\n';exit 0
fi
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
echo 'RGB-T raw_A+B, single GPU; native DLM denoise service and KV semantics'
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_groundanything_rgbt_zenith.py" --output "$TASK_OUTPUT" "$@"
