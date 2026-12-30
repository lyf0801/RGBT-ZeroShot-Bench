#!/usr/bin/env bash
# One frozen UniVG-R1 model replica.
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
PYTHON="${PYTHON:-$BASE/bin/python3.12}"
RUNTIME="$PROJECT_ROOT/.venvs/univgr1_t_zenith/runtime"
SITE="$BASE/lib/python3.12/site-packages"
MODEL=univgr1
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/univgr1/$TASK_RUN_ID}"
if [[ ! -v CUDA_VISIBLE_DEVICES ]]; then export CUDA_VISIBLE_DEVICES=0; fi
export PROJECT_ROOT ZENITH_HOME PYTHONHOME="$BASE" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$ZENITH_HOME/.cache/huggingface_univgr1_zenith"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
unset PYTHONPATH
if [[ "${1:-}" == --plan-only ]]; then
    echo "model=$MODEL modality=RGB-T gpus=1 single_process=1 output=$TASK_OUTPUT CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    printf '%q ' "$PYTHON" -u -S - "$TASK_OUTPUT" --resume "${@:2}"
    printf '\n'
    exit 0
fi
mkdir -p "$HF_HOME" "$(dirname "$TASK_OUTPUT")"
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT"; exit 2; }
echo 'modality=RGB-T raw A+B after frozen native Qwen2-VL visual merger; official UniVG-R1 prompt and decoder retained; single_process=1'
"$PYTHON" -u -S - "$TASK_OUTPUT" "$@" <<'BOOT'
import os, runpy, sys
from pathlib import Path
root = Path(os.environ['PROJECT_ROOT'])
base = Path(os.environ['PYTHONHOME'])
runtime = root / '.venvs/univgr1_t_zenith/runtime'
site = base / 'lib/python3.12/site-packages'
for path in (runtime, site):
    if not path.is_dir():
        raise FileNotFoundError(path)
sys.path[:0] = [str(root), str(root / 'scripts'), str(runtime), str(site)]
entry = root / 'scripts/evaluate_univgr1_rgbt_zenith.py'
zenith_home = Path(os.environ['ZENITH_HOME'])
data = zenith_home / 'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
sys.argv = [str(entry), '--output', sys.argv[1], '--data-root', str(data / 'image_data'),
            '--split-root', str(data / 'ref_data_shuffled'), '--device', 'cuda:0',
            '--resume', *sys.argv[2:]]
runpy.run_path(str(entry), run_name='__main__')
BOOT
