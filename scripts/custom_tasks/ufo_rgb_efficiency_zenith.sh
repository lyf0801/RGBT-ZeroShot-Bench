#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/GroundingDINO"
PYTHON="$BASE/bin/python3.9"
MODEL=ufo_rgb_efficiency
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/ufo/$TASK_RUN_ID}"
[[ -n "${CUDA_VISIBLE_DEVICES:-}" && "$CUDA_VISIBLE_DEVICES" != "scheduler default" ]] || { echo 'Set CUDA_VISIBLE_DEVICES to one GPU.' >&2; exit 2; }
export PROJECT_ROOT ZENITH_HOME PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_ufo_efficiency}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONHOME="$BASE"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ZENITH_HOME/.cache/ufo_rgb_efficiency}"
UFO_TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/ufo_rgb_efficiency}"
export TMPDIR="$UFO_TMPDIR" TMP="$UFO_TMPDIR" TEMP="$UFO_TMPDIR"
unset PYTHONPATH
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR" "$(dirname -- "$TASK_OUTPUT")"
[[ -x "$PYTHON" ]] || { echo "Missing UFO Python: $PYTHON" >&2; exit 2; }
[[ -f "$PROJECT_ROOT/checkpoints/ufo-internvl25-rec/official_assets_verified.json" ]] || { echo 'Official UFO assets are not fully verified.' >&2; exit 2; }
source "$SCRIPT_DIR/common.sh"
echo "model=UFO-InternVL2.5-8B-REC modality=RGB efficiency output=$TASK_OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
exec "$PYTHON" -u -S - "$TASK_OUTPUT" "$@" <<'PY'
import os, runpy, sys
from pathlib import Path
root = Path(os.environ['PROJECT_ROOT'])
base = Path(os.environ['ZENITH_HOME']) / 'miniconda3/envs/GroundingDINO'
paths = [root, root/'scripts', root/'.venvs/ufo_zenith/runtime', root/'vendor/UFO_zenith', base/'lib/python3.9/site-packages']
sys.path[:0] = [str(p) for p in paths]
script = root/'scripts/evaluate_ufo_rgb_efficiency.py'
sys.argv = [str(script), '--output', sys.argv[1], *sys.argv[2:]]
runpy.run_path(str(script), run_name='__main__')
PY
