#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON_BASE="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
PYTHON="$PYTHON_BASE/bin/python3.12"
MODEL=qwen3vl_4b_rgb_efficiency
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/qwen3vl_4b/$TASK_RUN_ID}"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == "scheduler default" ]]; then
    echo 'Set CUDA_VISIBLE_DEVICES to one GPU, e.g. CUDA_VISIBLE_DEVICES=1 bash scripts/custom_tasks/qwen3vl_4b_rgb_efficiency_zenith.sh --smoke-only' >&2
    exit 2
fi

export PROJECT_ROOT ZENITH_HOME MODEL TASK_RUN_ID TASK_OUTPUT PYTHON PYTHON_BASE
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHOME="$PYTHON_BASE"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_qwen3vl_4b}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ZENITH_HOME/.cache/qwen3vl_4b_rgb_efficiency}"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
export TMPDIR="${TMPDIR:-$ZENITH_HOME/.tmp/qwen3v4eff}"
export TMP="$TMPDIR" TEMP="$TMPDIR"
unset PYTHONPATH
mkdir -p -- "$HF_HOME" "$XDG_CACHE_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH" \
    "$TORCHINDUCTOR_CACHE_DIR" "$TMPDIR" "$(dirname -- "$TASK_OUTPUT")"
[[ -x "$PYTHON" ]] || { echo "Missing Qwen3-VL Python: $PYTHON" >&2; exit 2; }
for path in "$PROJECT_ROOT/.venvs/qwen2vl_t_zenith/runtime" \
            "$PROJECT_ROOT/.venvs/qwen2vl_t_zenith/karl_runtime" \
            "$PROJECT_ROOT/checkpoints/qwen3-vl-4b-instruct/integrity_verified.json"; do
    [[ -e "$path" ]] || { echo "Missing accepted Qwen3-VL dependency: $path" >&2; exit 2; }
done

exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
source "$SCRIPT_DIR/common.sh"
echo "model=Qwen3-VL-4B modality=RGB efficiency output=$TASK_OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/qwen3vl_4b_rgb_efficiency_bootstrap.py" --output "$TASK_OUTPUT" "$@"
