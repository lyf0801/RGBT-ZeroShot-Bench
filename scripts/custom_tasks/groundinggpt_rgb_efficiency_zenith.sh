#!/usr/bin/env bash
# Latest accepted GroundingGPT RGB: dedicated venv, normal startup, author task.
set -Eeuo pipefail
MODEL=groundinggpt_rgb_efficiency
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
PYTHON="$PROJECT_ROOT/.venvs/groundinggpt_t_zenith/bin/python"
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
default_output="$PROJECT_ROOT/runs/efficiency_rgb/groundinggpt/$TASK_RUN_ID"
if [[ "${1:-}" == --plan-only || "${1:-}" == --diagnostic-limit ]]; then
    default_output="$PROJECT_ROOT/runs/efficiency_diagnostics/groundinggpt/$TASK_RUN_ID"
fi
TASK_OUTPUT="${TASK_OUTPUT:-$default_output}"
export PROJECT_ROOT PYTHON TASK_OUTPUT
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export HF_HOME="$PROJECT_ROOT/checkpoints/groundinggpt-aux/t_zenith/hf"
export TORCH_HOME="$PROJECT_ROOT/checkpoints/groundinggpt-aux/t_zenith/torch"
export GROUNDINGGPT_IMAGEBIND_CHECKPOINT="$PROJECT_ROOT/checkpoints/groundinggpt-aux/imagebind_huge.pth"
export TMPDIR="$PROJECT_ROOT/runs/task_tmp/groundinggpt/efficiency"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec "$PYTHON" -u "$PROJECT_ROOT/scripts/groundinggpt_rgb_efficiency_bootstrap.py" --output "$TASK_OUTPUT" "$@"
