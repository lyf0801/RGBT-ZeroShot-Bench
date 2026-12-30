#!/usr/bin/env bash
# Single-GPU thermal LOCUS; original RGB launcher unchanged.
set -Eeuo pipefail
MODEL=locus
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
ZENITH_PYTHON_BASE="${ZENITH_PYTHON_BASE:-$ZENITH_HOME/miniconda3/envs/GroundingAnything}"
PYTHON="$ZENITH_PYTHON_BASE/bin/python3.12"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/locus/$TASK_RUN_ID}"
export PROJECT_ROOT ZENITH_HOME ZENITH_PYTHON_BASE
export ZENITH_DATA_HOME="$ZENITH_HOME/RGBTGrounding/dataset_and_pretrain_model/datasets/VG"
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_locus_zenith}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export PYTHONHOME="$ZENITH_PYTHON_BASE"
unset PYTHONPATH
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use"; exit 2; }
DATA_ROOT="$ZENITH_DATA_HOME/image_data"
SPLIT_ROOT="$ZENITH_DATA_HOME/ref_data_shuffled"
"$PYTHON" -u -S - "$TASK_OUTPUT" "$DATA_ROOT" "$SPLIT_ROOT" "$@" <<'PY'
import os, runpy, sys
from pathlib import Path
root = Path(os.environ['PROJECT_ROOT'])
extra = [root/'.venvs/locus_zenith/runtime', root/'.venvs/glm46v_zenith/runtime', root/'.venvs/egm/lib/python3.12/site-packages']
for path in extra:
    if not path.is_dir():
        raise FileNotFoundError(f'Missing LOCUS runtime dependency path: {path}')
sys.path[:0] = [str(root), str(root/'scripts'), *(str(path) for path in extra)]
script = root/'scripts/evaluate_locus_thermal_zenith.py'
sys.argv = [str(script), '--output', sys.argv[1], '--data-root', sys.argv[2],
            '--split-root', sys.argv[3], '--resume', *sys.argv[4:]]
runpy.run_path(str(script), run_name='__main__')
PY

for arg in "$@"; do [[ "$arg" == --check-only ]] && exit 0; done
"$PYTHON" -u -S - "$TASK_OUTPUT" <<'PYVERIFY'
import os,sys,runpy
from pathlib import Path
r=Path(os.environ['PROJECT_ROOT'])
sys.path[:0]=[str(r),str(r/'scripts'),str(r/'.venvs/locus_zenith/runtime'),str(r/'.venvs/glm46v_zenith/runtime'),str(r/'.venvs/egm/lib/python3.12/site-packages')]
f=r/'scripts/verify_llmdet.py';sys.argv=[str(f),sys.argv[1]];runpy.run_path(str(f),run_name='__main__')
PYVERIFY
