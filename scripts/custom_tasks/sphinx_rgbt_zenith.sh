#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/sphinx_t_zenith/bin/python}"
GPUS="${SPHINX_RGBT_GPUS:-8}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/sphinx/$TASK_RUN_ID}"
if [[ "$GPUS" != 8 && "$GPUS" != 2 ]]; then echo 'Use 8 GPUs for production or 2 for isolated smoke' >&2; exit 2; fi
if [[ "$GPUS" != 8 && "$TASK_OUTPUT" == */full ]]; then echo 'Reduced smoke must use an isolated output' >&2; exit 2; fi
if [[ "${MLP_WORKER_NUM:-1}" != 1 ]]; then echo 'SPHINX RGB-T requires one node with all model replicas local' >&2; exit 2; fi
export ZENITH_HOME PROJECT_ROOT PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_sphinx_rgbt}"
export TORCH_HOME="${TORCH_HOME:-$ZENITH_HOME/.cache/torch_sphinx}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ZENITH_HOME/.cache/sphinx_rgbt}"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" TMPDIR="$PROJECT_ROOT/runs/task_tmp/sphinx_rgbt"
unset PYTHONHOME PYTHONPATH
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/vendor/LLaMA2-Accessory"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$TMPDIR" "$(dirname -- "$TASK_OUTPUT")"
cd "$PROJECT_ROOT"
[[ -x "$PYTHON" ]] || { echo "Missing SPHINX Python: $PYTHON" >&2; exit 2; }
if [[ "${1:-}" == --plan-only ]]; then
  echo "model=sphinx modality=RGB-T nodes=1 replica_gpus=$GPUS output=$TASK_OUTPUT python=$PYTHON"
  exit 0
fi
for arg in "$@"; do
  if [[ "$arg" == --check-only ]]; then
    exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_sphinx_rgbt_ddp.py" --output "$TASK_OUTPUT" --expected-world-size "$GPUS" "$@"
  fi
done
if [[ "${WORLD_SIZE:-1}" != 1 && -n "${LOCAL_RANK:-}" ]]; then
  mkdir -p "$TASK_OUTPUT"
  exec > >(tee -a "$TASK_OUTPUT/worker_${RANK:-0}.log") 2>&1
else
  exec > >(tee -a "$TASK_OUTPUT.log") 2>&1
fi
echo "model=sphinx modality=RGB-T fusion=five_view_projected_tokens_A+B replica_gpus=$GPUS output=$TASK_OUTPUT python=$PYTHON"
if [[ "${WORLD_SIZE:-1}" != 1 && -n "${LOCAL_RANK:-}" ]]; then
  exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_sphinx_rgbt_ddp.py" --output "$TASK_OUTPUT" --expected-world-size "$GPUS" "$@"
fi
exec "$PYTHON" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$GPUS" \
  --log_dir "$TASK_OUTPUT/ddp_logs" --tee 3 \
  "$PROJECT_ROOT/scripts/evaluate_sphinx_rgbt_ddp.py" --output "$TASK_OUTPUT" --expected-world-size "$GPUS" "$@"
