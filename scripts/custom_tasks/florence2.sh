#!/usr/bin/env bash
BENCH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
set -Eeuo pipefail
MODEL=florence2
PROJECT_ROOT="${PROJECT_ROOT:-${BENCH_ROOT}}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/florence2/bin/python}"
export PATH="$(dirname "$PYTHON"):$PATH"
export TMPDIR=${HOME}/.tmp/florence2 TMP=${HOME}/.tmp/florence2 TEMP=${HOME}/.tmp/florence2
export HF_HOME=${HOME}/.cache/huggingface_florence2 XDG_CACHE_HOME=${HOME}/.cache/florence2
export TRANSFORMERS_CACHE="$HF_HOME" TORCH_HOME="$XDG_CACHE_HOME/torch" TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PROJECT_ROOT/scripts/florence2_runtime_shims:$PROJECT_ROOT/.venvs/griffong/lib/python3.12/site-packages:$PROJECT_ROOT/.venvs/griffong/runtime${PYTHONPATH:+:$PYTHONPATH}"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
"$PYTHON" -u scripts/evaluate_florence2.py --output "$TASK_OUTPUT" "$@"
for arg in "$@"; do [[ "$arg" == --check-only ]] && exit 0; done
"$PYTHON" scripts/verify_mllm_zero_shot.py "$TASK_OUTPUT"
echo "Completed: $TASK_OUTPUT/metrics.json"
