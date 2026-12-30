#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
PYTHON="$BASE/bin/python3.12"
MODEL=onevision2_rgb_efficiency
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/onevision2/$TASK_RUN_ID}"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == "scheduler default" ]]; then
    echo 'Set CUDA_VISIBLE_DEVICES to one GPU, e.g. CUDA_VISIBLE_DEVICES=0 bash scripts/custom_tasks/onevision2_rgb_efficiency_zenith.sh --smoke-only' >&2
    exit 2
fi

export PROJECT_ROOT ZENITH_HOME MODEL TASK_RUN_ID TASK_OUTPUT
export PYTHONHOME="$BASE" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_onevision2_zenith}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export TORCH_HOME="$ZENITH_HOME/.cache/torch_onevision2_zenith"
export CUDA_CACHE_PATH="$ZENITH_HOME/.cache/cuda_onevision2_zenith"
export TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/onevision2_rgb_efficiency/$TASK_RUN_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR"
unset PYTHONPATH
mkdir -p -- "$HF_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$TMPDIR" "$(dirname -- "$TASK_OUTPUT")"
[[ -x "$PYTHON" ]] || { echo "Missing OneVision-2 Python: $PYTHON" >&2; exit 2; }
for path in "$PROJECT_ROOT/.venvs/glm46v_zenith/runtime" \
            "$PROJECT_ROOT/.venvs/regionreasoner_zenith/runtime" \
            "$PROJECT_ROOT/.venvs/egm/lib/python3.12/site-packages" \
            "$PROJECT_ROOT/checkpoints/llava-onevision-2-8b-instruct"; do
    [[ -e "$path" ]] || { echo "Missing accepted OneVision-2 dependency: $path" >&2; exit 2; }
done

exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
source "$SCRIPT_DIR/common.sh"
echo "model=LLaVA-OneVision-2-8B-Instruct modality=RGB efficiency output=$TASK_OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/onevision2_rgb_efficiency_bootstrap.py" --output "$TASK_OUTPUT" "$@"
