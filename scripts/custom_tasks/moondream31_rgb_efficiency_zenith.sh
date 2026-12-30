#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON_BASE="${ZENITH_PYTHON_BASE:-$ZENITH_HOME/miniconda3/envs/GroundingAnything}"
PYTHON="$PYTHON_BASE/bin/python3.12"
MODEL=moondream31_rgb_efficiency
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/moondream31/$TASK_RUN_ID}"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == "scheduler default" ]]; then
    echo 'Set CUDA_VISIBLE_DEVICES to one GPU, e.g. CUDA_VISIBLE_DEVICES=0 bash scripts/custom_tasks/moondream31_rgb_efficiency_zenith.sh --smoke-only' >&2
    exit 2
fi

export PROJECT_ROOT ZENITH_HOME ZENITH_PYTHON_BASE MODEL TASK_RUN_ID TASK_OUTPUT
export PYTHONHOME="$PYTHON_BASE" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export HF_HOME="$ZENITH_HOME/.cache/huggingface_moondream31_zenith"
export TORCH_HOME="$ZENITH_HOME/.cache/torch_moondream31_zenith"
export CUDA_CACHE_PATH="$ZENITH_HOME/.cache/cuda_moondream31_zenith"
export XDG_CACHE_HOME="$ZENITH_HOME/.cache/moondream31_efficiency"
export TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/moondream31_rgb_efficiency/$TASK_RUN_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p -- "$HF_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME" \
    "$TMPDIR" "$(dirname -- "$TASK_OUTPUT")"
[[ -x "$PYTHON" ]] || { echo "Missing Moondream Python: $PYTHON" >&2; exit 2; }
for path in "$PROJECT_ROOT/.venvs/moondream31_zenith/runtime" \
            "$PROJECT_ROOT/.venvs/egm/lib/python3.12/site-packages" \
            "$PROJECT_ROOT/checkpoints/moondream3.1-9b-a2b/integrity_verified.json" \
            "$PROJECT_ROOT/.cache/moondream31/wheels"; do
    [[ -e "$path" ]] || { echo "Missing accepted Moondream runtime: $path" >&2; exit 2; }
done

exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
source "$SCRIPT_DIR/common.sh"
echo "model=Moondream3.1-9B-A2B modality=RGB efficiency output=$TASK_OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
unset PYTHONPATH
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/moondream31_rgb_efficiency_bootstrap.py" \
    --output "$TASK_OUTPUT" "$@"
