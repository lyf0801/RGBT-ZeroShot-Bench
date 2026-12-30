# shellcheck shell=bash
# Sourced by the individual Qwen RGB-T entry points.
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd -P)"
ZENITH_HOME="$(cd -- "$PROJECT_ROOT/../.." && pwd -P)"
BASE="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
PYTHON="$BASE/bin/python3.12"
GPUS="${QWEN_RGBT_GPUS:-8}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/$MODEL/full}"
TASK_OUTPUT="$(realpath -m -- "$TASK_OUTPUT")"
[[ "$GPUS" == 8 || "$GPUS" == 2 ]] || { echo 'Use 8 production GPUs or 2 smoke GPUs' >&2; exit 2; }
[[ "${MLP_WORKER_NUM:-1}" == 1 ]] || { echo 'Select one node with 8 GPUs' >&2; exit 2; }
case "$TASK_OUTPUT/" in
    "$PROJECT_ROOT/runs/custom_official_rgb/"*|"$PROJECT_ROOT/runs/custom_official_t/"*)
        echo 'RGB and T outputs are protected' >&2; exit 2 ;;
    "$PROJECT_ROOT/runs/custom_official_rgbt/"*)
        [[ "$GPUS" == 8 && "$TASK_OUTPUT" == "$PROJECT_ROOT/runs/custom_official_rgbt/$MODEL/full" ]] ||
            { echo 'Use an isolated TASK_OUTPUT for diagnostics' >&2; exit 2; } ;;
esac
[[ -x "$PYTHON" ]] || { echo "Missing interpreter: $PYTHON" >&2; exit 2; }
export PROJECT_ROOT ZENITH_HOME QWEN_RGBT_GPUS="$GPUS" PYTHONHOME="$BASE"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
unset PYTHONPATH
cd "$PROJECT_ROOT"
ENTRY="$PROJECT_ROOT/scripts/qwen_rgbt_bootstrap.py"
if [[ "${1:-}" == --plan-only ]]; then
    echo "model=$MODEL modality=RGB-T nodes=1 gpus=$GPUS output=$TASK_OUTPUT python=$PYTHON"
    exit 0
fi
if [[ "${1:-}" == --check-only ]]; then
    shift
    exec "$PYTHON" -u -S "$ENTRY" check "$MODEL" "$TASK_OUTPUT" "$@"
fi
mkdir -p -- "$(dirname -- "$TASK_OUTPUT")"
exec 9>>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
exec > >(tee -a "${TASK_OUTPUT}.log") 2>&1
exec "$PYTHON" -u -S "$ENTRY" launch "$MODEL" "$TASK_OUTPUT" "$@"
