#!/usr/bin/env bash
# Florence-2-large-ft current native REC RGB-T: frozen raw visual A+B, one GPU.
set -Eeuo pipefail
LAUNCHER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$LAUNCHER_DIR/../.." && pwd)}"
FLORENCE2_DATA_HOME="${FLORENCE2_DATA_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON="$PROJECT_ROOT/.venvs/florence2_t_zenith/bin/python"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/florence2/$TASK_RUN_ID}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PROJECT_ROOT FLORENCE2_DATA_HOME
export ZENITH_HOME="$FLORENCE2_DATA_HOME"
unset PYTHONHOME PYTHONPATH
export PYTHONPATH="$PROJECT_ROOT/scripts/florence2_runtime_shims:$PROJECT_ROOT/.venvs/griffong/lib/python3.12/site-packages:$PROJECT_ROOT/.venvs/florence2_t_zenith/runtime:$PROJECT_ROOT"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$FLORENCE2_DATA_HOME/.cache/huggingface_florence2_rgbt}"
export HF_MODULES_CACHE="$HF_HOME/modules"
export XDG_CACHE_HOME="$FLORENCE2_DATA_HOME/.cache/florence2_rgbt"
export TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export NO_PROXY="127.0.0.1,localhost,0.0.0.0,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"
export TMPDIR="$FLORENCE2_DATA_HOME/.tmp/florence2_rgbt_$$"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
cd "$PROJECT_ROOT"
if [[ ! -x "$PYTHON" ]]; then
    echo "Missing validated Florence-2-large-ft interpreter: $PYTHON" >&2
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
        --help|-h) exec "$PYTHON" -u "$PROJECT_ROOT/scripts/florence2_rgbt_bootstrap_zenith.py" --help ;;
        *) EVALUATOR_ARGS+=("$1"); shift ;;
    esac
done
if [[ "$PLAN_ONLY" == 1 ]]; then
    echo "model=florence2 modality=RGB-T gpus=1 device=cuda:0 output=$TASK_OUTPUT CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    printf '%q ' "$PYTHON" -u "$PROJECT_ROOT/scripts/florence2_rgbt_bootstrap_zenith.py" --output "$TASK_OUTPUT" --num-shards 1 --shard-id 0 --device cuda:0 "${EVALUATOR_ARGS[@]}"
    printf '\n'
    exit 0
fi
if [[ "$PLAN_ONLY" == 0 ]]; then
    mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TMPDIR" "$(dirname -- "$TASK_OUTPUT")"
    exec > >(tee -a "${TASK_OUTPUT}.log") 2>&1
fi
echo "model=florence2 modality=RGB-T fusion=raw_A+B engine=native_Florence2_FP16 nodes=1 gpus=1 output=$TASK_OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-scheduler default}"
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/florence2_rgbt_bootstrap_zenith.py" --output "$TASK_OUTPUT" --num-shards 1 --shard-id 0 --device cuda:0 "${EVALUATOR_ARGS[@]}"
