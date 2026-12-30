#!/usr/bin/env bash
# UPN-Large + ChatRex-7B RGB-T: frozen raw visual A+B, one node x8.
set -Eeuo pipefail
LAUNCHER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$LAUNCHER_DIR/../.." && pwd)}"
CHATREX_DATA_HOME="${CHATREX_DATA_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
CHATREX_PYTHON_BASE="${CHATREX_PYTHON_BASE:-$CHATREX_DATA_HOME/miniconda3/envs/GroundingAnything}"
PYTHON="$CHATREX_PYTHON_BASE/bin/python3.12"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/chatrex/$TASK_RUN_ID}"
export PROJECT_ROOT CHATREX_DATA_HOME CHATREX_PYTHON_BASE
export PYTHONHOME="$CHATREX_PYTHON_BASE" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$CHATREX_DATA_HOME/.cache/huggingface_chatrex_rgbt}"
export HF_MODULES_CACHE="$HF_HOME/modules"
export XDG_CACHE_HOME="$CHATREX_DATA_HOME/.cache/chatrex_rgbt"
export TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
unset PYTHONPATH
cd "$PROJECT_ROOT"
if [[ ! -x "$PYTHON" ]]; then
    echo "Missing validated ChatRex interpreter: $PYTHON" >&2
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
        --plan-only) PLAN_ONLY=1; EVALUATOR_ARGS+=("$1"); shift ;;
        *) EVALUATOR_ARGS+=("$1"); shift ;;
    esac
done
if [[ "$PLAN_ONLY" == 0 ]]; then
    mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$(dirname -- "$TASK_OUTPUT")"
    exec > >(tee -a "${TASK_OUTPUT}.log") 2>&1
fi
echo "model=chatrex modality=RGB-T fusion=raw_A+B dtype=FP32/BF16_autocast nodes=1 gpus=8 output=$TASK_OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-scheduler default}"
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/run_chatrex_rgbt_parallel_zenith.py" --output "$TASK_OUTPUT" "${EVALUATOR_ARGS[@]}"
