#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON_BASE="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
PYTHON="$PYTHON_BASE/bin/python3.12"
MODEL=realvlgr1_rgb_efficiency
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/realvlgr1/$TASK_RUN_ID}"
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == "scheduler default" ]]; then echo 'Set CUDA_VISIBLE_DEVICES to one GPU.' >&2; exit 2; fi
export PROJECT_ROOT ZENITH_HOME MODEL TASK_RUN_ID TASK_OUTPUT PYTHON PYTHON_BASE
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHOME="$PYTHON_BASE"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_realvlgr1}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ZENITH_HOME/.cache/realvlgr1_rgb_efficiency}"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
export TMPDIR="${TMPDIR:-$ZENITH_HOME/.tmp/realvlgr1eff}"; export TMP="$TMPDIR" TEMP="$TMPDIR"; unset PYTHONPATH
mkdir -p -- "$HF_HOME" "$XDG_CACHE_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$TORCHINDUCTOR_CACHE_DIR" "$TMPDIR" "$(dirname -- "$TASK_OUTPUT")"
[[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON" >&2; exit 2; }
for path in "$PROJECT_ROOT/scripts/realvlgr1_rgbt_dependencies.py" "$PROJECT_ROOT/checkpoints/realvlgr1-gspo-bbox-3b/integrity_verified.json"; do [[ -e "$path" ]] || { echo "Missing RealVLG dependency: $path" >&2; exit 2; }; done
exec 9>"${TASK_OUTPUT}.lock"; flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
source "$SCRIPT_DIR/common.sh"
echo "model=RealVLG-R1-GSPO-Bbox-3B modality=RGB efficiency output=$TASK_OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/realvlgr1_rgb_efficiency_bootstrap.py" --output "$TASK_OUTPUT" "$@"
