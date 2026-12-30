#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=llava_grounding
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="$(cd "$PROJECT_ROOT/../.." && pwd)"
PYTHON="$PROJECT_ROOT/.venvs/llava_grounding_t_zenith/bin/python"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/llava_grounding/$TASK_RUN_ID}"
unset PYTHONHOME PYTHONPATH
export PYTHONPATH="$PROJECT_ROOT/vendor/LLaVA-Grounding:$PROJECT_ROOT" PYTHONNOUSERSITE=1
export PATH="$(dirname "$PYTHON"):$PATH"
export TMPDIR="$PROJECT_ROOT/runs/task_tmp/llava_grounding_t/$TASK_RUN_ID"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export HF_HOME="$ZENITH_HOME/.cache/huggingface_llava_grounding_t"
export XDG_CACHE_HOME="$ZENITH_HOME/.cache/llava_grounding_t"
export TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TORCH_HOME="$PROJECT_ROOT/checkpoints/llava-grounding-torch"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME"
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
# Directory creation is shared across worker hosts, unlike some flock setups.
# Acquire the lock before starting evaluation.
"$PYTHON" -u scripts/llava_grounding_thermal_launch_guard_zenith.py --output "$TASK_OUTPUT" -- \
  bash -c '
    set -Eeuo pipefail
    py=$1; output=$2; shift 2
    "$py" -u scripts/evaluate_llava_grounding_thermal_zenith.py --output "$output" --resume "$@"
    for arg in "$@"; do [[ "$arg" == --check-only ]] && exit 0; done
    "$py" scripts/verify_mllm_zero_shot.py "$output"
    echo "Completed: $output/metrics.json"
  ' llava-grounding-thermal "$PYTHON" "$TASK_OUTPUT" "$@"
