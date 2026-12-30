#!/usr/bin/env bash
# One node. Eight workers each hold one frozen UFO model replica.
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
BASE="$ZENITH_HOME/miniconda3/envs/GroundingDINO"
PYTHON="${PYTHON:-$BASE/bin/python3.9}"
WORKERS="${UFO_RGBT_WORKERS:-8}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgbt/ufo/$TASK_RUN_ID}"
DATA_ROOT="$ZENITH_HOME/RGBTGrounding/dataset_and_pretrain_model/datasets/VG/image_data"
SPLIT_ROOT="$ZENITH_HOME/RGBTGrounding/dataset_and_pretrain_model/datasets/VG/ref_data_shuffled"
if [[ "$WORKERS" != 8 && "$WORKERS" != 2 ]]; then
    echo 'Use 8 workers for production or 2 for isolated smoke tests' >&2
    exit 2
fi
if [[ "${MLP_WORKER_NUM:-1}" != 1 ]]; then
    echo 'UFO RGB-T launcher requires one node with 8 GPUs' >&2
    exit 2
fi
if [[ "$WORKERS" != 8 && "$TASK_OUTPUT" == */full ]]; then
    echo 'Reduced-rank smoke must use a separate output directory' >&2
    exit 2
fi
export PROJECT_ROOT ZENITH_HOME HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_ufo_zenith}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHOME="$BASE" PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export TORCH_HOME="$ZENITH_HOME/.cache/torch_ufo_zenith" CUDA_CACHE_PATH="$ZENITH_HOME/.cache/cuda_ufo_zenith"
unset PYTHONPATH
[[ -x "$PYTHON" ]] || { echo "Missing UFO Python: $PYTHON" >&2; exit 2; }
[[ -f "$PROJECT_ROOT/checkpoints/ufo-internvl25-rec/official_assets_verified.json" ]] || {
    echo 'Official UFO REC-ft checkpoint has not passed full integrity verification' >&2
    exit 2
}
if [[ "${1:-}" == --plan-only ]]; then
    echo "model=ufo-internvl25-rec modality=RGB-T nodes=1 workers=$WORKERS output=$TASK_OUTPUT python=$PYTHON"
    exit 0
fi
mkdir -p "$HF_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$(dirname -- "$TASK_OUTPUT")"
cd "$PROJECT_ROOT"
exec > >(tee -a "${TASK_OUTPUT}.log") 2>&1
echo "model=ufo-internvl25-rec modality=RGB-T fusion=official_InternVL_extract_feature_raw_A+B nodes=1 workers=$WORKERS output=$TASK_OUTPUT python=$PYTHON"
"$PYTHON" -u -S - "$TASK_OUTPUT" "$DATA_ROOT" "$SPLIT_ROOT" "$WORKERS" "$@" <<'PY'
import os,runpy,sys
from pathlib import Path
root=Path(os.environ['PROJECT_ROOT'])
base=Path(os.environ['ZENITH_HOME'])/'miniconda3/envs/GroundingDINO'
paths=[root/'.venvs/ufo_zenith/runtime',root/'vendor/UFO_zenith',base/'lib/python3.9/site-packages']
for path in paths:
    if not path.is_dir(): raise FileNotFoundError(path)
sys.path[:0]=[str(root),str(root/'scripts'),*(str(path) for path in paths)]
script=root/'scripts/run_ufo_rgbt_parallel_zenith.py'
sys.argv=[str(script),'--output',sys.argv[1],'--data-root',sys.argv[2],'--split-root',sys.argv[3],'--workers',sys.argv[4],*sys.argv[5:]]
runpy.run_path(str(script),run_name='__main__')
PY
