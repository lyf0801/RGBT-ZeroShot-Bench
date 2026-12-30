#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
PYTHON="$BASE/bin/python3.12"
MODEL=llmdet_rgb_efficiency
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == "scheduler default" ]]; then
    echo 'Set CUDA_VISIBLE_DEVICES to exactly one GPU, e.g. CUDA_VISIBLE_DEVICES=0 bash scripts/custom_tasks/llmdet_rgb_efficiency_zenith.sh' >&2
    exit 2
fi
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/llmdet/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_HOME ZENITH_PROJECT_ROOT="$PROJECT_ROOT" MODEL TASK_RUN_ID
export PYTHONHOME="$BASE" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export NLTK_DATA="$PROJECT_ROOT/.cache/llmdet_rec/nltk_data"
export HF_HOME="${HF_HOME:-$PROJECT_ROOT/.cache/llmdet_rec/huggingface}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$PROJECT_ROOT/.cache/llmdet_efficiency}"
export TORCH_HOME="${TORCH_HOME:-$XDG_CACHE_HOME/torch}" CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$XDG_CACHE_HOME/cuda}"
TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/llmdet_rgb_efficiency/$TASK_RUN_ID}"
export TMPDIR TMP="$TMPDIR" TEMP="$TMPDIR"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/scripts:$PROJECT_ROOT/.venvs/llmdet_rec_packages:$PROJECT_ROOT/.venvs/egm/lib/python3.12/site-packages"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$TMPDIR" "$(dirname -- "$TASK_OUTPUT")"
[[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON" >&2; exit 2; }
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
source "$SCRIPT_DIR/common.sh"
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_llmdet_rgb_efficiency.py" --output "$TASK_OUTPUT" "$@"
