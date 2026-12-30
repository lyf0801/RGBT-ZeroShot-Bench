#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=shikra
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="$(cd "$PROJECT_ROOT/../.." && pwd)"
PYTHON="$PROJECT_ROOT/.venvs/shikra_t_zenith/bin/python"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/shikra/$TASK_RUN_ID}"
unset PYTHONHOME PYTHONPATH
export PYTHONPATH="$PROJECT_ROOT" PYTHONNOUSERSITE=1
export PATH="$(dirname "$PYTHON"):$PATH"
export TMPDIR="$PROJECT_ROOT/runs/task_tmp/shikra_t/$TASK_RUN_ID"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export HF_HOME="$ZENITH_HOME/.cache/huggingface_shikra_t"
export XDG_CACHE_HOME="$ZENITH_HOME/.cache/shikra_t"
export TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME"
# Resolve the original checkpoint's CLIP repo ID to existing pinned local assets.
"$PYTHON" - "$PROJECT_ROOT" "$HF_HOME" <<'CACHE'
import json,os,sys
from pathlib import Path
root=Path(sys.argv[1]);ck=root/'checkpoints/clip-vit-large-patch14'
revision=json.loads((ck/'integrity_verified.json').read_text())['revision']
repo=Path(sys.argv[2])/'hub/models--openai--clip-vit-large-patch14'
(repo/'snapshots').mkdir(parents=True,exist_ok=True);(repo/'refs').mkdir(exist_ok=True)
snapshot=repo/'snapshots'/revision
if not snapshot.exists():snapshot.symlink_to(os.path.relpath(ck,snapshot.parent))
(repo/'refs/main').write_text(revision)
CACHE
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
"$PYTHON" -u scripts/evaluate_shikra_thermal_zenith.py --output "$TASK_OUTPUT" --resume "$@"
for arg in "$@"; do [[ "$arg" == --check-only ]] && exit 0; done
"$PYTHON" scripts/verify_mllm_zero_shot.py "$TASK_OUTPUT"
echo "Completed: $TASK_OUTPUT/metrics.json"
