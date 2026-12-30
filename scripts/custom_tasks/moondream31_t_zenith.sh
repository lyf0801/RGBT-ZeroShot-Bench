#!/usr/bin/env bash
# Official Photon, one visible GPU, isolated thermal outputs and automatic resume.
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
PYTHON="$BASE/bin/python3.12"
export MODEL=moondream31 TASK_RUN_ID="${TASK_RUN_ID:-full}" PROJECT_ROOT ZENITH_HOME
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/moondream31/$TASK_RUN_ID}"
export HF_HOME="$ZENITH_HOME/.cache/huggingface_moondream31_zenith"
export TORCH_HOME="$ZENITH_HOME/.cache/torch_moondream31_zenith"
export CUDA_CACHE_PATH="$ZENITH_HOME/.cache/cuda_moondream31_zenith"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHOME="$BASE" PYTHONNOUSERSITE=1
export OMP_WAIT_POLICY=passive
mkdir -p "$HF_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH"
unset PYTHONPATH
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use"; exit 2; }
if [[ "${MOONDREAM31_MODE:-worker}" == env ]]; then
    exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/moondream31_thermal_bootstrap_zenith.py" env
fi
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/moondream31_thermal_bootstrap_zenith.py" worker \
    --data-root "$ZENITH_HOME/RGBTGrounding/dataset_and_pretrain_model/datasets/VG/image_data" \
    --split-root "$ZENITH_HOME/RGBTGrounding/dataset_and_pretrain_model/datasets/VG/ref_data_shuffled" \
    --output "$TASK_OUTPUT" --device cuda:0 --resume "$@"
