#!/usr/bin/env bash
BENCH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
set -Eeuo pipefail
MODEL=artemis
ZENITH_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$ZENITH_SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
ZENITH_PYTHON_BASE="${ZENITH_PYTHON_BASE:-$ZENITH_HOME/miniconda3/envs/GroundingAnything}"
PYTHON="$ZENITH_PYTHON_BASE/bin/python3.12"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_artemis_zenith}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
# The moved interpreter still contains its former Conda prefix. Set its new
# stdlib explicitly; -S bypasses obsolete venv .pth paths and startup hooks.
export PYTHONHOME="$ZENITH_PYTHON_BASE"
export TORCH_HOME="${TORCH_HOME:-$ZENITH_HOME/.cache/torch_artemis_zenith}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$ZENITH_HOME/.cache/cuda_artemis_zenith}"
mkdir -p "$TORCH_HOME" "$CUDA_CACHE_PATH"
unset PYTHONPATH
export ZENITH_PROJECT_ROOT="$PROJECT_ROOT"
export ZENITH_DATA_HOME="$ZENITH_HOME"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
RESUME_ARGS=()
[[ -f "$TASK_OUTPUT/protocol.json" ]] && RESUME_ARGS+=(--resume)
"$PYTHON" -S - --output "$TASK_OUTPUT" \
    --data-root "$ZENITH_HOME/RGBTGrounding/dataset_and_pretrain_model/datasets/VG/image_data" \
    --split-root "$ZENITH_HOME/RGBTGrounding/dataset_and_pretrain_model/datasets/VG/ref_data_shuffled" \
    "${RESUME_ARGS[@]}" "$@" <<'PY'
import os
import runpy
import sys
from pathlib import Path

root = Path(os.environ['ZENITH_PROJECT_ROOT'])
# Dedicated artemis dependencies first; reuse relocated base packages read-only.
paths = [root/'vendor/Artemis_zenith/qwen_vl_utils', root/'.venvs/artemis_zenith/runtime', root/'.venvs/egm/lib/python3.12/site-packages']
for path in paths:
    if not path.is_dir():
        raise FileNotFoundError(f'Missing relocated dependency directory: {path}')
sys.path[:0] = [str(root), str(root / 'scripts')] + [str(path) for path in paths]
# Dataset all/rgb links also retain the former absolute prefix. Build a private
# image view in this task's temp directory; leave the shared dataset untouched.
data_index = sys.argv.index('--data-root') + 1
data_root = Path(sys.argv[data_index])
original = data_root / 'rgbtvg/rgbtvg-images/all/rgb'
view = Path(os.environ['TMPDIR']) / 'zenith_image_data'
view_rgb = view / 'rgbtvg/rgbtvg-images/all/rgb'
view_rgb.mkdir(parents=True, exist_ok=True)
print('[artemis] Preparing private relocated image index',flush=True)
for count,entry in enumerate(original.iterdir(),1):
    if count % 4000 == 0: print(f'[artemis] Image index: {count} entries',flush=True)
    link = view_rgb / entry.name
    if link.is_symlink(): continue
    target = entry
    if entry.is_symlink():
        old = os.readlink(entry)
        if old.startswith('${HOME}/'):
            relocated = Path(os.environ['ZENITH_DATA_HOME']) / old[len('${HOME}/'):]
            if relocated.is_file():
                target = relocated
    link = view_rgb / entry.name
    if not link.is_symlink():
        if link.exists():
            raise FileExistsError(link)
        link.symlink_to(target)
sys.argv[data_index] = str(view)

script = root / 'scripts/evaluate_artemis_zenith.py'
sys.argv[0] = str(script)
runpy.run_path(str(script), run_name='__main__')
PY
