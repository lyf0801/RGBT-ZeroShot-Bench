#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON_BASE="${PYTHON_BASE:-$ZENITH_HOME/miniconda3/envs/GroundingAnything}"
PYTHON="$PYTHON_BASE/bin/python3.12"
MODEL=wedetect_rgb_efficiency
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/wedetect/$TASK_RUN_ID}"
[[ -n "${CUDA_VISIBLE_DEVICES:-}" && "$CUDA_VISIBLE_DEVICES" != "scheduler default" ]] || { echo 'Set CUDA_VISIBLE_DEVICES to one GPU.' >&2; exit 2; }
export PROJECT_ROOT ZENITH_HOME PYTHONHOME="$PYTHON_BASE" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_wedetect_efficiency}"
export HF_MODULES_CACHE="${HF_MODULES_CACHE:-$HF_HOME/modules}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ZENITH_HOME/.cache/wedetect_efficiency}"
export TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
U_TMP="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/wedetect_rgb_efficiency}"
export TMPDIR="$U_TMP" TMP="$U_TMP" TEMP="$U_TMP"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
mkdir -p "$HF_HOME" "$HF_MODULES_CACHE" "$XDG_CACHE_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" \
    "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH" "$U_TMP" "$(dirname -- "$TASK_OUTPUT")"
[[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON" >&2; exit 2; }
[[ -f "$PROJECT_ROOT/checkpoints/wedetect-ref-4b/integrity_verified.json" ]] || { echo 'Missing verified WeDetect-Ref checkpoint.' >&2; exit 2; }
[[ -f "$PROJECT_ROOT/checkpoints/wedetect-base-uni/wedetect_base_uni.pth" ]] || { echo 'Missing WeDetect-Base-Uni checkpoint.' >&2; exit 2; }
cd "$PROJECT_ROOT"
source "$SCRIPT_DIR/common.sh"
echo "model=WeDetect-Ref-4B+Base-Uni modality=RGB efficiency output=$TASK_OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/wedetect_rgb_efficiency_bootstrap.py" --output "$TASK_OUTPUT" "$@"
