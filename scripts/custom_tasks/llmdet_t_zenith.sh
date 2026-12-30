#!/usr/bin/env bash
# Single GPU. Separate official-REC selection from historical HF-max scores.
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="${LLMDET_PYTHON_BASE:-$ZENITH_HOME/miniconda3/envs/GroundingAnything}"
PYTHON="$BASE/bin/python3.12"
MODEL=llmdet
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/llmdet/$TASK_RUN_ID}"
export PROJECT_ROOT MODEL TASK_RUN_ID
export PYTHONHOME="$BASE" PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export NLTK_DATA="$PROJECT_ROOT/.cache/llmdet_rec/nltk_data"
export HF_HOME="$PROJECT_ROOT/.cache/llmdet_rec/huggingface"
export CUDA_CACHE_PATH="$PROJECT_ROOT/.cache/llmdet_rec/cuda"
unset PYTHONPATH
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT"; exit 2; }
"$PYTHON" -u -S scripts/llmdet_thermal_bootstrap_zenith.py worker --output "$TASK_OUTPUT" "$@"
if [[ " $* " != *" --check-only "* ]]; then
    "$PYTHON" -u -S scripts/llmdet_thermal_bootstrap_zenith.py verify "$TASK_OUTPUT"
fi
