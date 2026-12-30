#!/usr/bin/env bash
# EGM-8B current native REC RGB-T: frozen raw visual A+B, one node x8.
set -Eeuo pipefail
LAUNCHER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$LAUNCHER_DIR/../.." && pwd)}"
EGM_DATA_HOME="${EGM_DATA_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON="$PROJECT_ROOT/.venvs/egm_t_zenith/bin/python"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/egm8b/$TASK_RUN_ID}"
export PROJECT_ROOT EGM_DATA_HOME
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$EGM_DATA_HOME/.cache/huggingface_egm_rgbt}"
export HF_MODULES_CACHE="$HF_HOME/modules"
export XDG_CACHE_HOME="$EGM_DATA_HOME/.cache/egm_rgbt"
export TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export NO_PROXY="127.0.0.1,localhost,0.0.0.0,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"
export TMPDIR="$EGM_DATA_HOME/.tmp/egm_rgbt_$$"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export FLASHINFER_WORKSPACE_BASE="$XDG_CACHE_HOME/flashinfer"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
cd "$PROJECT_ROOT"
if [[ ! -x "$PYTHON" ]]; then
    echo "Missing validated EGM-8B interpreter: $PYTHON" >&2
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
        --plan-only|--help|-h) PLAN_ONLY=1; EVALUATOR_ARGS+=("$1"); shift ;;
        *) EVALUATOR_ARGS+=("$1"); shift ;;
    esac
done
"$PYTHON" -u "$PROJECT_ROOT/scripts/run_egm_rgbt_parallel_zenith.py" --output "$TASK_OUTPUT" --plan-only "${EVALUATOR_ARGS[@]}" >/dev/null
if [[ "$PLAN_ONLY" == 0 ]]; then
    mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$FLASHINFER_WORKSPACE_BASE" "$TMPDIR" "$(dirname -- "$TASK_OUTPUT")"
    exec > >(tee -a "${TASK_OUTPUT}.log") 2>&1
fi
echo "model=egm8b modality=RGB-T fusion=raw_A+B engine=native_SGLang_0.5.5_dtype_auto nodes=1 gpus=8 output=$TASK_OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-scheduler default}"
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/run_egm_rgbt_parallel_zenith.py" --output "$TASK_OUTPUT" "${EVALUATOR_ARGS[@]}"
