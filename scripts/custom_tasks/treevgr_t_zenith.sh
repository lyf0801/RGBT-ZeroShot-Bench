#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
MODEL=treevgr
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/karl_t_zenith/bin/python}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/treevgr/$TASK_RUN_ID}"
unset PYTHONHOME PYTHONPATH
export PYTHONPATH="$PROJECT_ROOT/.venvs/treevgr_rec_zenith/flash_site:$PROJECT_ROOT/scripts:$PROJECT_ROOT"
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="$PROJECT_ROOT/runs/task_tmp/treevgr_mod8/t"
CHECK_ONLY=0
for ARG in "$@"; do [[ "$ARG" == --check-only ]] && CHECK_ONLY=1; done
if [[ "$CHECK_ONLY" == 0 ]]; then

    :
fi
source "$SCRIPT_DIR/common.sh"
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "TreeVGR output already has a launcher: $TASK_OUTPUT" >&2; exit 2; }
"$PYTHON" -u scripts/run_treevgr_parallel_zenith.py --modality T --output "$TASK_OUTPUT" --gpus "${TREEVGR_GPUS:-0,1,2,3,4,5,6,7}" --resume "$@"
