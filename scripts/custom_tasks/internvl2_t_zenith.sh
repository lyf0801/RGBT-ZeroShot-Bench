#!/usr/bin/env bash
# Single-GPU thermal REC entry for the official InternVL2-8B checkpoint.
# Reuse the RGB dependency versions through a relocated Thermal-only venv.
set -Eeuo pipefail
MODEL=internvl2
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/internvl2_t_zenith/bin/python}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/internvl2/$TASK_RUN_ID}"
unset PYTHONHOME
export PROJECT_ROOT ZENITH_HOME PYTHONNOUSERSITE=1 PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/.venvs/internvl2_flash/site-packages${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_internvl2_t}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ZENITH_HOME/.cache/internvl2_t}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="${TMPDIR:-$PROJECT_ROOT/runs/task_tmp/internvl2_t/$TASK_RUN_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR"
source "$SCRIPT_DIR/common.sh"
"$PYTHON" - <<'PY'
import importlib.metadata
import os
from pathlib import Path
from transformers import AutoTokenizer

expected = {'transformers': '4.44.2', 'tokenizers': '0.19.1', 'sentencepiece': '0.2.0'}
actual = {name: importlib.metadata.version(name) for name in expected}
if actual != expected:
    raise RuntimeError(f'InternVL2 requires the verified RGB tokenizer dependencies: {expected}; got {actual}')
tokenizer = AutoTokenizer.from_pretrained(
    str(Path(os.environ['PROJECT_ROOT']) / 'checkpoints/internvl2-8b'),
    trust_remote_code=True, use_fast=False, local_files_only=True)
if not callable(tokenizer) or not tokenizer.encode('test'):
    raise RuntimeError('Official InternVL2 tokenizer failed its startup check')
print(f'RGB-compatible tokenizer preflight passed: {actual}', flush=True)
PY
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_internvl2_thermal_zenith.py" --output "$TASK_OUTPUT" --resume "$@"
