#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
MODEL=sphinx_rgb_efficiency
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/sphinx_t_zenith/bin/python}"
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/sphinx/$TASK_RUN_ID}"
[[ -n "${CUDA_VISIBLE_DEVICES:-}" && "$CUDA_VISIBLE_DEVICES" != "scheduler default" ]] || { echo 'Set CUDA_VISIBLE_DEVICES to one GPU.' >&2; exit 2; }
export PROJECT_ROOT ZENITH_HOME MODEL PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PROJECT_ROOT/vendor/LLaMA2-Accessory:$PROJECT_ROOT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_sphinx_efficiency}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ZENITH_HOME/.cache/sphinx_rgb_efficiency}"
export TORCH_HOME="${TORCH_HOME:-$ZENITH_HOME/.cache/torch_sphinx}" \
       CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$XDG_CACHE_HOME/cuda}" \
       TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/sphinx_rgb_efficiency}"
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$TMPDIR" "$(dirname -- "$TASK_OUTPUT")"
[[ -x "$PYTHON" ]] || { echo "Missing SPHINX Python: $PYTHON" >&2; exit 2; }
cd "$PROJECT_ROOT"
echo "model=SPHINX-v2-1k modality=RGB efficiency output=$TASK_OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_sphinx_rgb_efficiency.py" --output "$TASK_OUTPUT" "$@"
