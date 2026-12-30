#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON="$PROJECT_ROOT/.venvs/pr1_t_zenith/bin/python3.12"
MODEL=pr1_rgb_efficiency
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/pr1/$TASK_RUN_ID}"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == "scheduler default" ]]; then
    echo 'Set CUDA_VISIBLE_DEVICES to one GPU, e.g. CUDA_VISIBLE_DEVICES=0 bash scripts/custom_tasks/pr1_rgb_efficiency_zenith.sh --smoke-only' >&2
    exit 2
fi

export PROJECT_ROOT ZENITH_HOME MODEL TASK_RUN_ID TASK_OUTPUT PYTHON
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export VLLM_WORKER_MULTIPROC_METHOD=spawn XFORMERS_IGNORE_FLASH_VERSION_CHECK=1
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_pr1}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ZENITH_HOME/.cache/pr1}"
export TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
source "$PROJECT_ROOT/scripts/custom_tasks/pr1_tmp.sh"
pr1_select_tmpdir "${TMPDIR:-$ZENITH_HOME/.tmp/pr1_eff}"
unset PYTHONHOME PYTHONPATH
mkdir -p -- "$HF_HOME" "$XDG_CACHE_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" \
    "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH" "$TMPDIR" "$(dirname -- "$TASK_OUTPUT")"
[[ -x "$PYTHON" ]] || { echo "Missing PR1 Python: $PYTHON" >&2; exit 2; }
for path in "$PROJECT_ROOT/.venvs/pr1/lib/python3.12/site-packages" \
            "$PROJECT_ROOT/.venvs/egm/lib/python3.12/site-packages" \
            "$PROJECT_ROOT/vendor/PR1/eval/evaluate_grounding.py" \
            "$PROJECT_ROOT/checkpoints/pr1-grounding/integrity_verified.json"; do
    [[ -e "$path" ]] || { echo "Missing PR1 RGB dependency: $path" >&2; exit 2; }
done

exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
source "$SCRIPT_DIR/common.sh"
echo "model=PR1-Grounding-2B modality=RGB efficiency output=$TASK_OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
"$PYTHON" -u "$PROJECT_ROOT/scripts/pr1_rgb_efficiency_bootstrap.py" --output "$TASK_OUTPUT" "$@"
