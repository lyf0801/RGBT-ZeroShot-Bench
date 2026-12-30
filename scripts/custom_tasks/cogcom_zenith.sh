#!/usr/bin/env bash
# CogCoM only: relocated interpreter and private overlay, eight full GPU replicas.
set -Eeuo pipefail
MODEL=cogcom
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/pytorch2.3.1"
PYTHON="$BASE/bin/python3.10"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
export PROJECT_ROOT ZENITH_HOME PYTHONHOME="$BASE" PYTHONNOUSERSITE=1
export XDG_CACHE_HOME="$ZENITH_HOME/.cache/cogcom_zenith"
export HF_HOME="$ZENITH_HOME/.cache/huggingface_cogcom_zenith"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DS_BUILD_OPS=0 WANDB_MODE=disabled
unset PYTHONPATH
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
DATA_ROOT="$ZENITH_HOME/RGBTGrounding/dataset_and_pretrain_model/datasets/VG/image_data"
SPLIT_ROOT="$ZENITH_HOME/RGBTGrounding/dataset_and_pretrain_model/datasets/VG/ref_data_shuffled"
[[ -f "$PROJECT_ROOT/checkpoints/cogcom-grounding-17b/official_assets.json" ]] || { echo 'Official CogCoM checkpoint is not fully downloaded and verified.'; exit 2; }
"$PYTHON" -u -S - "$TASK_OUTPUT" "$DATA_ROOT" "$SPLIT_ROOT" "$@" <<'PY'
import os, runpy, sys
from pathlib import Path
root = Path(os.environ['PROJECT_ROOT'])
base = Path(os.environ['PYTHONHOME'])
sys.path[:0] = [str(root), str(root/'scripts'), str(root/'.venvs/cogcom_zenith/runtime'), str(base/'lib/python3.10/site-packages')]
script = root/'scripts/run_cogcom_parallel_zenith.py'
sys.argv = [str(script), '--output', sys.argv[1], '--data-root', sys.argv[2], '--split-root', sys.argv[3], '--workers', '8', *sys.argv[4:]]
runpy.run_path(str(script), run_name='__main__')
PY
