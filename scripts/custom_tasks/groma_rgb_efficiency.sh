#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
PYTHON="$PROJECT_ROOT/.venvs/cogvlm/bin/python"
RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/groma/$RUN_ID}"
cd "$PROJECT_ROOT"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/groma_rgb/$RUN_ID}"
mkdir -p "$TMPDIR" "$(dirname "$OUTPUT")"
[[ -x "$PYTHON" ]] || { echo "Missing interpreter: $PYTHON" >&2; exit 2; }
echo "model=groma_rgb_efficiency output=$OUTPUT python=$PYTHON CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-scheduler default}"
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_groma_rgb_efficiency.py" --output "$OUTPUT" "$@"
