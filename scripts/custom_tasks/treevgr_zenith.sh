#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
MODEL=treevgr
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/karl_t_zenith/bin/python}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_rgb/treevgr/$TASK_RUN_ID}"
unset PYTHONHOME PYTHONPATH
export PYTHONPATH="$PROJECT_ROOT/.venvs/treevgr_rec_zenith/flash_site:$PROJECT_ROOT/scripts:$PROJECT_ROOT"
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="$PROJECT_ROOT/runs/task_tmp/treevgr_mod8/rgb"
# Task containers may not have a writable system cache. Keep compilation
# caches on the mounted project volume, scoped to this RGB launcher.
export PYTORCH_KERNEL_CACHE_PATH="$TMPDIR/torch_kernels"
export CUDA_CACHE_PATH="$TMPDIR/cuda_cache"
mkdir -p "$PYTORCH_KERNEL_CACHE_PATH" "$CUDA_CACHE_PATH"
[[ -w "$PYTORCH_KERNEL_CACHE_PATH" && -w "$CUDA_CACHE_PATH" ]] || { echo "TreeVGR RGB cache is not writable" >&2; exit 2; }
# Synchronous CUDA launches help diagnose errors during RGB evaluation.
# Set TREEVGR_CUDA_LAUNCH_BLOCKING=0 for asynchronous execution.
# The efficiency launcher uses its own timing settings.
export CUDA_LAUNCH_BLOCKING="${TREEVGR_CUDA_LAUNCH_BLOCKING:-1}"
[[ "$CUDA_LAUNCH_BLOCKING" == 0 || "$CUDA_LAUNCH_BLOCKING" == 1 ]] || { echo "TREEVGR_CUDA_LAUNCH_BLOCKING must be 0 or 1" >&2; exit 2; }
source "$SCRIPT_DIR/common.sh"
echo "[TreeVGR RGB] CUDA recovery mode: CUDA_LAUNCH_BLOCKING=$CUDA_LAUNCH_BLOCKING; kernel_cache=$PYTORCH_KERNEL_CACHE_PATH; existing modulo shards resume unchanged."
if [[ "$#" == 3 && "$1" == --first-test-request && "$2" == --output ]]; then
    [[ ! -e "$3" && "$(basename -- "$3")" == smoke_* ]] || exit 2
    exec "$PYTHON" -u scripts/evaluate_treevgr_rec.py --modality RGB --world-size 1 --rank 0 \
        --device cuda:0 --datasets rgbtvg_flir --splits test --limit 1 --output "$3"
fi
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "TreeVGR output already has a launcher: $TASK_OUTPUT" >&2; exit 2; }
"$PYTHON" -u scripts/run_treevgr_parallel_zenith.py --modality RGB --output "$TASK_OUTPUT" --gpus "${TREEVGR_GPUS:-0,1,2,3,4,5,6,7}" --resume "$@"
