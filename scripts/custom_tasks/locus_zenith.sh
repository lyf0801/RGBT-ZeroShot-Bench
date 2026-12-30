#!/usr/bin/env bash
# Eight-GPU RGB evaluation.
set -Eeuo pipefail
MODEL=locus
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="${ZENITH_HOME:-$(cd "$PROJECT_ROOT/../.." && pwd)}"
ZENITH_PYTHON_BASE="${ZENITH_PYTHON_BASE:-$ZENITH_HOME/miniconda3/envs/GroundingAnything}"
PYTHON="$ZENITH_PYTHON_BASE/bin/python3.12"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
export PROJECT_ROOT ZENITH_HOME ZENITH_PYTHON_BASE
export ZENITH_DATA_HOME="$ZENITH_HOME/RGBTGrounding/dataset_and_pretrain_model/datasets/VG"
export HF_HOME="${HF_HOME:-$ZENITH_HOME/.cache/huggingface_locus_zenith}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export PYTHONHOME="$ZENITH_PYTHON_BASE"
unset PYTHONPATH
source "$PROJECT_ROOT/scripts/custom_tasks/common.sh"
DATA_ROOT="$ZENITH_DATA_HOME/image_data"
SPLIT_ROOT="$ZENITH_DATA_HOME/ref_data_shuffled"
for path in "$PROJECT_ROOT/checkpoints/locus-2b/integrity_verified.json" \
            "$PROJECT_ROOT/checkpoints/locus-qwen3vl-2b-base/integrity_verified.json" \
            "$DATA_ROOT/rgbtvg/rgbtvg-images/all/rgb" "$SPLIT_ROOT"; do
    [[ -e "$path" ]] || { echo "Missing required LOCUS input: $path"; exit 2; }
done
# Reuse exactly one native worker for a bounded diagnostic request.
if [[ "$#" == 1 && "$1" == --first-test-request ]]; then
    [[ "$(basename -- "$TASK_OUTPUT")" == smoke_* ]] || { echo 'Use an isolated smoke_* output' >&2; exit 2; }
    exec bash "$PROJECT_ROOT/scripts/custom_tasks/locus_worker_zenith.sh" \
        --output "$TASK_OUTPUT" --data-root "$DATA_ROOT" --split-root "$SPLIT_ROOT" \
        --datasets rgbtvg_flir --splits test --limit 1
fi
"$PYTHON" -u -S - "$TASK_OUTPUT" "$DATA_ROOT" "$SPLIT_ROOT" "$@" <<'PY'
import os, runpy, sys
from pathlib import Path
root = Path(os.environ['PROJECT_ROOT'])
extra = [root/'.venvs/locus_zenith/runtime', root/'.venvs/glm46v_zenith/runtime', root/'.venvs/egm/lib/python3.12/site-packages']
for path in extra:
    if not path.is_dir():
        raise FileNotFoundError(f'Missing LOCUS runtime dependency path: {path}')
sys.path[:0] = [str(root), str(root/'scripts'), *(str(path) for path in extra)]
script = root/'scripts/run_locus_parallel_zenith.py'
sys.argv = [str(script), '--output', sys.argv[1], '--data-root', sys.argv[2],
            '--split-root', sys.argv[3], '--workers', '8', *sys.argv[4:]]
runpy.run_path(str(script), run_name='__main__')
PY
