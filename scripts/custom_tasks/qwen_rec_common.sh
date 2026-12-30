#!/usr/bin/env bash
# Qwen REC evaluation on one visible GPU.
set -Eeuo pipefail
PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd -P)"
cd "$PROJECT_ROOT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
TASK_FAMILY=qwen3vl
TASK_PREVIOUS=
for TASK_ARGUMENT in "$@"; do
  if [[ "$TASK_PREVIOUS" == --family ]]; then TASK_FAMILY="$TASK_ARGUMENT"; fi
  case "$TASK_ARGUMENT" in --family=*) TASK_FAMILY="${TASK_ARGUMENT#--family=}" ;; esac
  TASK_PREVIOUS="$TASK_ARGUMENT"
done
# GPU visibility is inherited from the scheduler or CUDA_VISIBLE_DEVICES.
if [[ -v PYTHON && -n "$PYTHON" ]]; then
  exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_qwen.py" "$@"
fi
TASK_HOME="$(cd "$PROJECT_ROOT/../.." && pwd -P)"
TASK_BASE="$TASK_HOME/miniconda3/envs/GroundingAnything"
if [[ "$TASK_FAMILY" == qwen35 || "$TASK_FAMILY" == qwen38 ]]; then
  if [[ ! -x "$TASK_BASE/bin/python3.12" ]]; then
    echo 'Existing Qwen3.5/3.8 Python3.12 runtime missing; set PYTHON to the matching interpreter.' >&2
    exit 1
  fi
  export PYTHONHOME="$TASK_BASE"
  exec "$TASK_BASE/bin/python3.12" -u -S "$PROJECT_ROOT/scripts/qwen_rec_bootstrap.py" "$@"
fi
TASK_CANDIDATES=("$PROJECT_ROOT/.venvs/karl/bin/python" "$PROJECT_ROOT/.venvs/karl_t_zenith/bin/python")
for TASK_PYTHON in "${TASK_CANDIDATES[@]}"; do
  if [[ -x "$TASK_PYTHON" ]] && "$TASK_PYTHON" -c 'import encodings, torch, transformers' >/dev/null 2>&1; then
    exec "$TASK_PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_qwen.py" "$@"
  fi
done
if [[ ! -x "$TASK_BASE/bin/python3.12" ]]; then
  echo "No usable existing Python. Set PYTHON to this machine's Qwen3-VL interpreter." >&2
  exit 1
fi
export PYTHONHOME="$TASK_BASE"
exec "$TASK_BASE/bin/python3.12" -u -S "$PROJECT_ROOT/scripts/qwen_rec_bootstrap.py" "$@"
