#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
PYTHON="$BASE/bin/python3.12"
MODEL=vlmr1_rgb_efficiency
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/vlmr1/$TASK_RUN_ID}"
[[ -n "${CUDA_VISIBLE_DEVICES:-}" && "$CUDA_VISIBLE_DEVICES" != "scheduler default" ]] || { echo 'Set CUDA_VISIBLE_DEVICES to one GPU.' >&2; exit 2; }
export PROJECT_ROOT ZENITH_HOME PYTHONHOME="$BASE" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PROJECT_ROOT/scripts:$PROJECT_ROOT:$PROJECT_ROOT/.venvs/egm/lib/python3.12/site-packages"
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_vlmr1_efficiency}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
U_TMP="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/vlmr1_rgb_efficiency}"; export TMPDIR="$U_TMP" TMP="$U_TMP" TEMP="$U_TMP"
mkdir -p "$HF_HOME" "$U_TMP" "$(dirname -- "$TASK_OUTPUT")"
[[ -x "$PYTHON" ]] || { echo "Missing VLM-R1 Python: $PYTHON" >&2; exit 2; }
[[ -f "$PROJECT_ROOT/checkpoints/vlmr1-rec-3b/integrity_verified.json" ]] || { echo 'Missing verified VLM-R1 checkpoint.' >&2; exit 2; }
cd "$PROJECT_ROOT"; source "$SCRIPT_DIR/common.sh"
echo "model=VLM-R1-REC-3B modality=RGB efficiency output=$TASK_OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/evaluate_vlmr1_rgb_efficiency.py" --output "$TASK_OUTPUT" "$@"
