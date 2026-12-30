#!/usr/bin/env bash
# One node, original split index % 8.
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd -- "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
PYTHON="${PYTHON:-$BASE/bin/python3.12}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/ophrg/full}"
WORKERS="${WORKERS:-8}"
export PROJECT_ROOT ZENITH_HOME PYTHONHOME="$BASE" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export HF_HOME="$ZENITH_HOME/.cache/huggingface_ophrg_rgbt" XDG_CACHE_HOME="$ZENITH_HOME/.cache/ophrg_rgbt"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TMPDIR="$ZENITH_HOME/.tmp/ophrg_rgbt" TMP="$ZENITH_HOME/.tmp/ophrg_rgbt" TEMP="$ZENITH_HOME/.tmp/ophrg_rgbt"
unset PYTHONPATH
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR" "$(dirname -- "$TASK_OUTPUT")"
cd -- "$PROJECT_ROOT"
[[ -x "$PYTHON" ]] || { echo "Missing interpreter: $PYTHON" >&2; exit 2; }
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
exec > >(tee -a "${TASK_OUTPUT}.log") 2>&1
echo "model=ophrg modality=RGB-T workers=$WORKERS output=$TASK_OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-scheduler default}"
"$PYTHON" -u -S scripts/ophrg_rgbt_parallel_bootstrap.py --launch --workers "$WORKERS" \
    --output "$TASK_OUTPUT" --num-shards "$WORKERS" "$@"
