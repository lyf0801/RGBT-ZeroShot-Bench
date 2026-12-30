#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON_BASE="${PYTHON_BASE:-$ZENITH_HOME/miniconda3/envs/pytorch2.3.1}"
PYTHON="$PYTHON_BASE/bin/python"
MODEL=vpp_llava_rgb_efficiency
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/vpp_llava/$TASK_RUN_ID}"
[[ -n "${CUDA_VISIBLE_DEVICES:-}" && "$CUDA_VISIBLE_DEVICES" != "scheduler default" ]] || { echo 'Set CUDA_VISIBLE_DEVICES to one GPU.' >&2; exit 2; }
export PROJECT_ROOT ZENITH_HOME PYTHONHOME="$PYTHON_BASE" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PROJECT_ROOT/scripts:$PROJECT_ROOT:$PROJECT_ROOT/vendor/VPP-LLaVA:$PROJECT_ROOT/.venvs/vpp_llava/lib/python3.10/site-packages:$PYTHON_BASE/lib/python3.10/site-packages"
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_vpp_llava_efficiency}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
U_TMP="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/vpp_llava_rgb_efficiency}"
export TMPDIR="$U_TMP" TMP="$U_TMP" TEMP="$U_TMP"
mkdir -p "$HF_HOME" "$U_TMP" "$(dirname -- "$TASK_OUTPUT")"
[[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON" >&2; exit 2; }
[[ -f "$PROJECT_ROOT/checkpoints/vpp-llava-13b/integrity_verified.json" ]] || { echo 'Missing verified VPP-LLaVA checkpoint.' >&2; exit 2; }
cd "$PROJECT_ROOT"
source "$SCRIPT_DIR/common.sh"
echo "model=VPP-LLaVA-13B modality=RGB efficiency output=$TASK_OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
exec "$PYTHON" -u -S "$PROJECT_ROOT/scripts/vpp_llava_rgb_efficiency_bootstrap.py" --output "$TASK_OUTPUT" "$@"
