#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
DATA_HOME="${DATA_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/locateanything_t_zenith/bin/python}"
MODEL=locateanything_rgb_efficiency
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/locateanything/$TASK_RUN_ID}"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == "scheduler default" ]]; then
    echo 'Set CUDA_VISIBLE_DEVICES to one GPU, e.g. CUDA_VISIBLE_DEVICES=1 bash scripts/custom_tasks/locateanything_rgb_efficiency_zenith.sh --smoke-only' >&2
    exit 2
fi

unset PYTHONHOME PYTHONPATH
export PROJECT_ROOT DATA_HOME MODEL TASK_RUN_ID TASK_OUTPUT
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export HF_HOME="${HF_HOME:-$DATA_HOME/.cache/locateanything_efficiency}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$DATA_HOME/.cache/locateanything_efficiency}"
export TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/locateanything_rgb_efficiency/$TASK_RUN_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export PYTHONPATH="$PROJECT_ROOT/scripts:$PROJECT_ROOT"
mkdir -p -- "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR" "$(dirname -- "$TASK_OUTPUT")"
[[ -x "$PYTHON" ]] || { echo "Missing accepted LocateAnything Python: $PYTHON" >&2; exit 2; }

exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
source "$SCRIPT_DIR/common.sh"
echo "model=locateanything modality=RGB efficiency output=$TASK_OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_locateanything_rgb_efficiency.py" --output "$TASK_OUTPUT" "$@"
