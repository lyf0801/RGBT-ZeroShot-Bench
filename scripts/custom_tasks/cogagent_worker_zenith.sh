#!/usr/bin/env bash
BENCH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
set -Eeuo pipefail
MODEL=cogagent
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/pytorch2.3.1"
PYTHON="$BASE/bin/python3.10"
export PYTHONHOME="$BASE" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_cogagent_zenith}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME="$ZENITH_HOME/.cache/torch_cogagent_zenith"
export CUDA_CACHE_PATH="$ZENITH_HOME/.cache/cuda_cogagent_zenith"
mkdir -p "$TORCH_HOME" "$CUDA_CACHE_PATH"
export PROJECT_ROOT ZENITH_HOME
unset PYTHONPATH
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
"$PYTHON" -u -S - "$@" <<'PY'
import os, runpy, sys
from pathlib import Path
root=Path(os.environ['PROJECT_ROOT'])
base=Path(os.environ['ZENITH_HOME'])/'miniconda3/envs/pytorch2.3.1'
paths=[root/'.venvs/cogagent_zenith/runtime',base/'lib/python3.10/site-packages']
for path in paths:
    if not path.is_dir(): raise FileNotFoundError(path)
sys.path[:0]=[str(root),str(root/'scripts'),*(str(p) for p in paths)]
args=sys.argv[1:]
data_index=args.index('--data-root')+1
data_root=Path(args[data_index])
original=data_root/'rgbtvg/rgbtvg-images/all/rgb'
view=Path(os.environ['TMPDIR'])/'rgb_image_view'
view_rgb=view/'rgbtvg/rgbtvg-images/all/rgb'
view_rgb.mkdir(parents=True,exist_ok=True)
print('[cogagent] Building private relocated RGB index',flush=True)
for count,entry in enumerate(original.iterdir(),1):
    link=view_rgb/entry.name
    if link.exists() or link.is_symlink(): continue
    target=entry
    if entry.is_symlink():
        old=os.readlink(entry)
        if old.startswith('${HOME}/'):
            relocated=Path(os.environ['ZENITH_HOME'])/old[len('${HOME}/'):]
            if relocated.is_file(): target=relocated
    link.symlink_to(target)
    if count%10000==0: print(f'[cogagent] indexed {count} RGB links',flush=True)
args[data_index]=str(view)
sys.argv=[str(root/'scripts/evaluate_cogagent_zenith.py'),*args]
runpy.run_path(sys.argv[0],run_name='__main__')
PY
