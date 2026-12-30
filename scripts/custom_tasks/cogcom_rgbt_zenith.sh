#!/usr/bin/env bash
# CogCoM-grounding-17B RGB-T: frozen raw visual A+B, one node x8.
set -Eeuo pipefail
LAUNCHER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$LAUNCHER_DIR/../.." && pwd)}"
COGCOM_DATA_HOME="${COGCOM_DATA_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
COGCOM_PYTHON_BASE="${COGCOM_PYTHON_BASE:-$COGCOM_DATA_HOME/miniconda3/envs/pytorch2.3.1}"
PYTHON="$COGCOM_PYTHON_BASE/bin/python3.10"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/cogcom/$TASK_RUN_ID}"
export PROJECT_ROOT COGCOM_DATA_HOME COGCOM_PYTHON_BASE
export PYTHONHOME="$COGCOM_PYTHON_BASE" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$COGCOM_DATA_HOME/.cache/huggingface_cogcom_rgbt}"
export HF_MODULES_CACHE="$HF_HOME/modules"
export XDG_CACHE_HOME="$COGCOM_DATA_HOME/.cache/cogcom_rgbt"
export TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export DS_BUILD_OPS=0 WANDB_MODE=disabled
export SAT_HOME="$XDG_CACHE_HOME/sat" MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch_extensions"
export LD_LIBRARY_PATH="$COGCOM_PYTHON_BASE/lib/python3.10/site-packages/torch/lib:$COGCOM_PYTHON_BASE/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
unset PYTHONPATH
cd "$PROJECT_ROOT"
if [[ ! -x "$PYTHON" ]]; then
    echo "Missing validated CogCoM interpreter: $PYTHON" >&2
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
echo "model=cogcom modality=RGB-T fusion=raw_A+B dtype=BF16 nodes=1 gpus=8 output=$TASK_OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-scheduler default}"
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/run_cogcom_rgbt_parallel_zenith.py" --output "$TASK_OUTPUT" "${EVALUATOR_ARGS[@]}"
