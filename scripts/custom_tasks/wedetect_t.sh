#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=wedetect
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
WEDETECT_HOME="$(cd "$PROJECT_ROOT/../.." && pwd)"
unset PYTHONHOME
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/wedetect/bin/python}"
export PATH="$(dirname "$PYTHON"):$PATH"
export TMPDIR=$WEDETECT_HOME/.tmp/wedetect_t TMP=$WEDETECT_HOME/.tmp/wedetect_t TEMP=$WEDETECT_HOME/.tmp/wedetect_t
export HF_HOME=$WEDETECT_HOME/.cache/huggingface_wedetect
export HF_MODULES_CACHE=$WEDETECT_HOME/.cache/huggingface_wedetect/modules
export XDG_CACHE_HOME=$WEDETECT_HOME/.cache/wedetect
export TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
EVALUATOR_ARGS=()
while (($#)); do
  case "$1" in
    --output)
      [[ $# -ge 2 ]] || { echo '--output requires a directory' >&2; exit 2; }
      TASK_OUTPUT="$2"; shift 2 ;;
    --output=*) TASK_OUTPUT="${1#*=}"; shift ;;
    *) EVALUATOR_ARGS+=("$1"); shift ;;
  esac
done
export TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/wedetect/full}"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR"
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
"$PYTHON" -u scripts/evaluate_wedetect_thermal.py --output "$TASK_OUTPUT" --resume "${EVALUATOR_ARGS[@]}"
for arg in "${EVALUATOR_ARGS[@]}"; do [[ "$arg" == --check-only ]] && exit 0; done
"$PYTHON" scripts/verify_mllm_zero_shot.py "$TASK_OUTPUT"
echo "Completed: $TASK_OUTPUT/metrics.json"
