#!/usr/bin/env bash
# Gemma4-E4B-it current native REC RGB-T: frozen raw visual A+B, one GPU.
set -Eeuo pipefail
LAUNCHER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$LAUNCHER_DIR/../.." && pwd)}"
GEMMA4_DATA_HOME="${GEMMA4_DATA_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$GEMMA4_DATA_HOME/miniconda3/envs/GroundingAnything"
PYTHON="$BASE/bin/python3.12"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/gemma4_e4b/$TASK_RUN_ID}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PROJECT_ROOT GEMMA4_DATA_HOME
export ZENITH_HOME="$GEMMA4_DATA_HOME"
unset PYTHONPATH
export PYTHONHOME="$BASE"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$GEMMA4_DATA_HOME/.cache/huggingface_gemma4_e4b_rgbt}"
export HF_MODULES_CACHE="$HF_HOME/modules"
export XDG_CACHE_HOME="$GEMMA4_DATA_HOME/.cache/gemma4_e4b_rgbt"
export TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export NO_PROXY="127.0.0.1,localhost,0.0.0.0,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"
export TMPDIR="$GEMMA4_DATA_HOME/.tmp/gemma4_e4b_rgbt_$$"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
cd "$PROJECT_ROOT"
if [[ ! -x "$PYTHON" ]]; then
    echo "Missing validated Gemma4-E4B-it interpreter: $PYTHON" >&2
    exit 2
fi
PLAN_ONLY=0
EVALUATOR_ARGS=()
while (($#)); do
    case "$1" in
        --output)
            [[ $# -ge 2 ]] || { echo '--output requires a directory' >&2; exit 2; }
            TASK_OUTPUT="$2"; shift 2 ;;
        --output=*) TASK_OUTPUT="${1#*=}"; shift ;;
        --plan-only) PLAN_ONLY=1; shift ;;
        --help|-h) exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/gemma4_e4b_rgbt_bootstrap_zenith.py" --help ;;
        *) EVALUATOR_ARGS+=("$1"); shift ;;
    esac
done
if [[ "$PLAN_ONLY" == 1 ]]; then
    echo "model=gemma4_e4b modality=RGB-T gpus=1 device=cuda:0 output=$TASK_OUTPUT CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    printf '%q ' "$PYTHON" -u -S "$PROJECT_ROOT/scripts/gemma4_e4b_rgbt_bootstrap_zenith.py" --output "$TASK_OUTPUT" --num-shards 1 --shard-id 0 --device cuda:0 "${EVALUATOR_ARGS[@]}"
    printf '\n'
    exit 0
fi
if [[ "$PLAN_ONLY" == 0 ]]; then
    mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TMPDIR" "$(dirname -- "$TASK_OUTPUT")"
    exec > >(tee -a "${TASK_OUTPUT}.log") 2>&1
fi
echo "model=gemma4_e4b modality=RGB-T fusion=raw_A+B engine=native_Gemma4_BF16 nodes=1 gpus=1 output=$TASK_OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-scheduler default}"
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/gemma4_e4b_rgbt_bootstrap_zenith.py" --output "$TASK_OUTPUT" --num-shards 1 --shard-id 0 --device cuda:0 "${EVALUATOR_ARGS[@]}"
