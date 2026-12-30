#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON_BASE="${PYTHON_BASE:-$ZENITH_HOME/miniconda3/envs/GroundingAnything}"
PYTHON="$PYTHON_BASE/bin/python3.12"
MODEL=vlxseek_rgb_efficiency
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/vlxseek/$TASK_RUN_ID}"
[[ -n "${CUDA_VISIBLE_DEVICES:-}" && "$CUDA_VISIBLE_DEVICES" != "scheduler default" ]] || { echo 'Set CUDA_VISIBLE_DEVICES to one GPU.' >&2; exit 2; }
export PROJECT_ROOT ZENITH_HOME PYTHONHOME="$PYTHON_BASE" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_vlxseek_efficiency}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export TORCH_HOME="${TORCH_HOME:-$ZENITH_HOME/.cache/torch_vlxseek_efficiency}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$ZENITH_HOME/.cache/cuda_vlxseek_efficiency}"
U_TMP="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/vlxseek_rgb_efficiency}"
export TMPDIR="$U_TMP" TMP="$U_TMP" TEMP="$U_TMP"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$U_TMP" "$(dirname -- "$TASK_OUTPUT")"
[[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON" >&2; exit 2; }
[[ -f "$PROJECT_ROOT/checkpoints/vlx-seek-1.5-10b/integrity_verified.json" ]] || { echo 'Missing verified VLX-Seek checkpoint.' >&2; exit 2; }
[[ -f "$PROJECT_ROOT/checkpoints/wedetect-base-uni/integrity_verified.json" ]] || { echo 'Missing verified WeDetect-Uni checkpoint.' >&2; exit 2; }
cd "$PROJECT_ROOT"
source "$SCRIPT_DIR/common.sh"
echo "model=VLX-Seek-1.5-10B+WeDetect-Uni modality=RGB efficiency output=$TASK_OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/vlxseek_rgb_efficiency_bootstrap.py" --output "$TASK_OUTPUT" "$@"
