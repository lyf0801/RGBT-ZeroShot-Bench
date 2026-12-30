#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON_BASE="$ZENITH_HOME/miniconda3/envs/pytorch2.3.1"
PYTHON="$PYTHON_BASE/bin/python3.10"
MODEL=pink_rgb_efficiency
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/pink/$TASK_RUN_ID}"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == "scheduler default" ]]; then
    echo 'Set CUDA_VISIBLE_DEVICES to one GPU, e.g. CUDA_VISIBLE_DEVICES=0 bash scripts/custom_tasks/pink_rgb_efficiency_zenith.sh --smoke-only' >&2
    exit 2
fi

export PROJECT_ROOT ZENITH_HOME MODEL TASK_RUN_ID TASK_OUTPUT PYTHON_BASE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_pink}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ZENITH_HOME/.cache/pink_rgb_efficiency}"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/pink_rgb_efficiency/$TASK_RUN_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR"
unset PYTHONHOME PYTHONPATH
mkdir -p -- "$HF_HOME" "$XDG_CACHE_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$TMPDIR" \
    "$(dirname -- "$TASK_OUTPUT")"
[[ -x "$PYTHON" ]] || { echo "Missing PINK Python: $PYTHON" >&2; exit 2; }
for path in "$PROJECT_ROOT/.venvs/pink/lib/python3.10/site-packages" \
            "$PROJECT_ROOT/.venvs/pink_t_zenith/lib/python3.10/site-packages" \
            "$PROJECT_ROOT/vendor/Pink-official" \
            "$PROJECT_ROOT/checkpoints/pink-refcoco/integrity_verified.json" \
            "$PROJECT_ROOT/checkpoints/llama2-7b-chat/integrity_verified.json" \
            "$PROJECT_ROOT/checkpoints/clip-vit-large-patch14/integrity_verified.json"; do
    [[ -e "$path" ]] || { echo "Missing accepted PINK dependency: $path" >&2; exit 2; }
done

exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
source "$SCRIPT_DIR/common.sh"
echo "model=PINK modality=RGB efficiency output=$TASK_OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/pink_rgb_efficiency_bootstrap.py" --output "$TASK_OUTPUT" "$@"
