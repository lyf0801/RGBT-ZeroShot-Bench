#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
DATA_HOME="$(cd -- "$PROJECT_ROOT/../.." && pwd)"
MODALITY=rgb
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venvs/locateanything_t_zenith/bin/python}"
OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgb/locateanything/${TASK_RUN_ID:-full}}"
if [[ "${1:-}" == --print-command ]]; then
  printf 'project=%s\npython=%s\nmodality=%s\noutput=%s\nevaluator=%s\n' "$PROJECT_ROOT" "$PYTHON_BIN" "$MODALITY" "$OUTPUT" "$PROJECT_ROOT/scripts/evaluate_locateanything.py"
  exit 0
fi
unset PYTHONHOME PYTHONPATH
export PYTHONPATH="$PROJECT_ROOT" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$DATA_HOME/.cache/locateanything" XDG_CACHE_HOME="$DATA_HOME/.cache/locateanything"
export TMPDIR="$PROJECT_ROOT/runs/task_tmp/locateanything/rgb"
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p -- "$HF_HOME" "$TMPDIR" "$(dirname -- "$OUTPUT")"
cd -- "$PROJECT_ROOT"
echo "model=locateanything modality=rgb output=$OUTPUT python=$PYTHON_BIN CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-scheduler default} expression_normalization=none"
"$PYTHON_BIN" -u scripts/evaluate_locateanything.py --modality rgb --output "$OUTPUT" "$@" 2>&1 | tee -a "${OUTPUT}.log"
