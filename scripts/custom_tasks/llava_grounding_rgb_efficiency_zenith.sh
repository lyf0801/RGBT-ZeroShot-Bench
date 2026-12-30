#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
MODEL=llava_grounding_rgb_efficiency
BASE="$ZENITH_HOME/miniconda3/envs/pytorch2.3.1"
PYTHON="$PROJECT_ROOT/.venvs/llava_grounding_t_zenith/bin/python"
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == "scheduler default" ]]; then
    echo 'Set CUDA_VISIBLE_DEVICES to exactly one GPU, e.g. CUDA_VISIBLE_DEVICES=0 bash scripts/custom_tasks/llava_grounding_rgb_efficiency_zenith.sh' >&2
    exit 2
fi
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/llava_grounding/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_HOME ZENITH_PROJECT_ROOT="$PROJECT_ROOT" ZENITH_DATA_HOME="$ZENITH_HOME"
export MODEL PYTHON TASK_OUTPUT PYTHONHOME="$BASE" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_llava_grounding_efficiency}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ZENITH_HOME/.cache/llava_grounding_efficiency}"
export TORCH_HOME="$PROJECT_ROOT/checkpoints/llava-grounding-torch"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/llava_grounding_rgb_efficiency/$TASK_RUN_ID}"
export TMPDIR TMP="$TMPDIR" TEMP="$TMPDIR"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/scripts:$PROJECT_ROOT/.venvs/llava_grounding_t_zenith/lib/python3.10/site-packages:$PROJECT_ROOT/vendor/LLaVA-Grounding:$PROJECT_ROOT/vendor/LLaVA-Grounding/llava/model/openseed/body/encoder/ops"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR" "$(dirname -- "$TASK_OUTPUT")"
[[ -x "$PYTHON" ]] || { echo "Missing LLaVA interpreter: $PYTHON" >&2; exit 2; }
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
source "$SCRIPT_DIR/common.sh"
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_llava_grounding_rgb_efficiency.py" --output "$TASK_OUTPUT" "$@"
