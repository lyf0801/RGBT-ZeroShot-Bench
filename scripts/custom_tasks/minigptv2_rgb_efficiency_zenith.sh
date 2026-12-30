#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON_BASE="${MINIGPT_PYTHON_BASE:-$ZENITH_HOME/miniconda3/envs/pytorch2.3.1}"
PYTHON="$PYTHON_BASE/bin/python3.10"
MODEL=minigptv2_rgb_efficiency
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/minigptv2/$TASK_RUN_ID}"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == "scheduler default" ]]; then
    echo 'Set CUDA_VISIBLE_DEVICES to one GPU, e.g. CUDA_VISIBLE_DEVICES=1 bash scripts/custom_tasks/minigptv2_rgb_efficiency_zenith.sh --smoke-only' >&2
    exit 2
fi

export PROJECT_ROOT ZENITH_HOME MINIGPT_PYTHON_BASE MODEL TASK_RUN_ID TASK_OUTPUT
export PYTHONHOME="$PYTHON_BASE" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_minigptv2_efficiency}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ZENITH_HOME/.cache/minigptv2_efficiency}"
export TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/minigptv2_rgb_efficiency/$TASK_RUN_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
mkdir -p -- "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR" "$TORCH_HOME/hub/checkpoints" "$(dirname -- "$TASK_OUTPUT")"
[[ -x "$PYTHON" ]] || { echo "Missing MiniGPT-v2 Python: $PYTHON" >&2; exit 2; }
for path in "$PROJECT_ROOT/.venvs/minigptv2/lib/python3.10/site-packages/transformers" \
            "$PROJECT_ROOT/checkpoints/minigpt-v2/checkpoint_stage3.pth" \
            "$PROJECT_ROOT/checkpoints/llama2-7b-chat/tokenizer.model" \
            "$PROJECT_ROOT/checkpoints/groundinggpt-aux/eva_vit_g.pth"; do
    [[ -e "$path" ]] || { echo "Missing accepted MiniGPT-v2 runtime: $path" >&2; exit 2; }
done
EVA_CACHE="$TORCH_HOME/hub/checkpoints/eva_vit_g.pth"
if [[ ! -e "$EVA_CACHE" && ! -L "$EVA_CACHE" ]]; then
    ln -s "$(realpath --relative-to="$TORCH_HOME/hub/checkpoints" "$PROJECT_ROOT/checkpoints/groundinggpt-aux/eva_vit_g.pth")" "$EVA_CACHE"
fi
[[ "$EVA_CACHE" -ef "$PROJECT_ROOT/checkpoints/groundinggpt-aux/eva_vit_g.pth" ]] || { echo 'Unexpected EVA cache artifact' >&2; exit 2; }

exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
source "$SCRIPT_DIR/common.sh"
echo "model=MiniGPT-v2 modality=RGB efficiency output=$TASK_OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
export PYTHONPATH="$PROJECT_ROOT/scripts:$PROJECT_ROOT/vendor/MiniGPT-4:$PROJECT_ROOT/.venvs/minigptv2/lib/python3.10/site-packages:$PROJECT_ROOT"
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_minigptv2_rgb_efficiency.py" --output "$TASK_OUTPUT" "$@"
