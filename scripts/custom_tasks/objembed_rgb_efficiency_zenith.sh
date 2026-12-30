#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON_BASE="${ZENITH_PYTHON_BASE:-$ZENITH_HOME/miniconda3/envs/GroundingAnything}"
PYTHON="$PYTHON_BASE/bin/python3.12"
MODEL=objembed_rgb_efficiency
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/objembed/$TASK_RUN_ID}"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == "scheduler default" ]]; then
    echo 'Set CUDA_VISIBLE_DEVICES to one GPU, e.g. CUDA_VISIBLE_DEVICES=0 bash scripts/custom_tasks/objembed_rgb_efficiency_zenith.sh --smoke-only' >&2
    exit 2
fi

export PROJECT_ROOT ZENITH_HOME ZENITH_PYTHON_BASE MODEL TASK_RUN_ID TASK_OUTPUT
export PYTHONHOME="$PYTHON_BASE" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_objembed_efficiency}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ZENITH_HOME/.cache/objembed_efficiency}"
export HF_MODULES_CACHE="${HF_MODULES_CACHE:-$HF_HOME/modules}"
export TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/objembed_rgb_efficiency/$TASK_RUN_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p -- "$HF_HOME" "$HF_MODULES_CACHE" "$XDG_CACHE_HOME" "$TORCH_HOME" \
    "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH" "$TMPDIR" \
    "$(dirname -- "$TASK_OUTPUT")"
[[ -x "$PYTHON" ]] || { echo "Missing ObjEmbed Python: $PYTHON" >&2; exit 2; }
for path in "$PROJECT_ROOT/.venvs/objembed_t_zenith/runtime" \
            "$PROJECT_ROOT/.venvs/egm/lib/python3.12/site-packages" \
            "$PROJECT_ROOT/checkpoints/objembed-4b/integrity_verified.json" \
            "$PROJECT_ROOT/checkpoints/wedetect-base-uni/wedetect_base_uni.pth" \
            "$PROJECT_ROOT/vendor/ObjEmbed"; do
    [[ -e "$path" ]] || { echo "Missing accepted ObjEmbed dependency: $path" >&2; exit 2; }
done

exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
source "$SCRIPT_DIR/common.sh"
echo "model=WeDetect-Base-Uni+ObjEmbed-4B modality=RGB efficiency output=$TASK_OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
unset PYTHONPATH
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/objembed_rgb_efficiency_bootstrap.py" --output "$TASK_OUTPUT" "$@"
