#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/shikra_t_zenith/bin/python}"
GPUS="${SHIKRA_RGBT_GPUS:-8}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/shikra/$TASK_RUN_ID}"
if [[ "$GPUS" != 8 && "$GPUS" != 2 ]]; then echo 'Use 8 GPUs for production or 2 for isolated smoke' >&2; exit 2; fi
if [[ "$GPUS" != 8 && "$TASK_OUTPUT" == */full ]]; then echo 'Reduced smoke must use an isolated output' >&2; exit 2; fi
if [[ "${MLP_WORKER_NUM:-1}" != 1 ]]; then echo 'Shikra RGB-T requires one node with all ranks local' >&2; exit 2; fi
export ZENITH_HOME PROJECT_ROOT PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_shikra_rgbt}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ZENITH_HOME/.cache/shikra_rgbt}"
export TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" TMPDIR="$PROJECT_ROOT/runs/task_tmp/shikra_rgbt"
unset PYTHONHOME PYTHONPATH
export PYTHONPATH="$PROJECT_ROOT/vendor/Shikra:$PROJECT_ROOT" PYTHONNOUSERSITE=1
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR" "$(dirname -- "$TASK_OUTPUT")"
cd "$PROJECT_ROOT"
[[ -x "$PYTHON" ]] || { echo "Missing Shikra Python: $PYTHON" >&2; exit 2; }
# The merged checkpoint config refers to CLIP by its Hub repo ID before the
# native loader replaces it with the pinned local tower path.
"$PYTHON" - "$PROJECT_ROOT" "$HF_HOME" <<'CACHE'
import json, os, sys
from pathlib import Path
root = Path(sys.argv[1])
clip = root / 'checkpoints/clip-vit-large-patch14'
revision = json.loads((clip / 'integrity_verified.json').read_text())['revision']
repo = Path(sys.argv[2]) / 'hub/models--openai--clip-vit-large-patch14'
(repo / 'snapshots').mkdir(parents=True, exist_ok=True)
(repo / 'refs').mkdir(exist_ok=True)
snapshot = repo / 'snapshots' / revision
if snapshot.exists() and not snapshot.is_symlink():
    raise SystemExit(f'Unexpected existing CLIP cache snapshot: {snapshot}')
if not snapshot.exists():
    snapshot.symlink_to(os.path.relpath(clip, snapshot.parent))
(repo / 'refs/main').write_text(revision)
CACHE
if [[ "${1:-}" == --plan-only ]]; then
  echo "model=shikra modality=RGB-T nodes=1 gpus=$GPUS output=$TASK_OUTPUT python=$PYTHON"
  exit 0
fi
for arg in "$@"; do
  if [[ "$arg" == --check-only ]]; then
    exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_shikra_rgbt_ddp.py" --output "$TASK_OUTPUT" --expected-world-size "$GPUS" "$@"
  fi
done
if [[ "${WORLD_SIZE:-1}" != 1 && -n "${LOCAL_RANK:-}" ]]; then
  mkdir -p "$TASK_OUTPUT"
  exec > >(tee -a "$TASK_OUTPUT/worker_${RANK:-0}.log") 2>&1
else
  exec > >(tee -a "${TASK_OUTPUT}.log") 2>&1
fi
echo "model=shikra modality=RGB-T fusion=raw_F_RGB+F_T_before_mm_projector precision=FP16 nodes=1 gpus=$GPUS output=$TASK_OUTPUT python=$PYTHON"
if [[ "${WORLD_SIZE:-1}" != 1 && -n "${LOCAL_RANK:-}" ]]; then
  exec "$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_shikra_rgbt_ddp.py" --output "$TASK_OUTPUT" --expected-world-size "$GPUS" "$@"
fi
exec "$PYTHON" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$GPUS" \
  --log_dir "$TASK_OUTPUT/ddp_logs" --tee 3 \
  "$PROJECT_ROOT/scripts/evaluate_shikra_rgbt_ddp.py" --output "$TASK_OUTPUT" --expected-world-size "$GPUS" "$@"
