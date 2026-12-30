#!/usr/bin/env bash
# Single-GPU REC evaluation for RGB or thermal images.
set -Eeuo pipefail
MODEL="$1"
MODALITY="$2"
shift 2
case "$MODALITY" in RGB|T) ;; *) echo 'Expected RGB or T' >&2; exit 2;; esac
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
ZENITH_HOME="$(cd "$PROJECT_ROOT/../.." && pwd)"
cd "$PROJECT_ROOT"
case "$MODEL" in
    cogvlm|groma)
        unset PYTHONHOME PYTHONPATH
        export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
        exec "$PROJECT_ROOT/.venvs/cogvlm/bin/python" -u "scripts/evaluate_$MODEL.py" --modality "$MODALITY" "$@"
        ;;
    deepeyes|keye15)
        BASE="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
        PYTHON="$BASE/bin/python3.12"
        export PYTHONHOME="$BASE"
        PYTHON_FLAGS=(-S)
        ;;
    groundinggpt) PYTHON="$PROJECT_ROOT/.venvs/groundinggpt_t_zenith/bin/python";unset PYTHONHOME;PYTHON_FLAGS=();;
    *) echo 'Unknown evaluation model' >&2;exit 2;;
esac
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
unset PYTHONPATH
export HF_HOME="$ZENITH_HOME/.cache/huggingface_${MODEL}_zenith"
if [[ "$MODEL" == groundinggpt ]];then
    export HF_HOME="$PROJECT_ROOT/checkpoints/groundinggpt-aux/t_zenith/hf"
    export TORCH_HOME="$PROJECT_ROOT/checkpoints/groundinggpt-aux/t_zenith/torch"
    export GROUNDINGGPT_IMAGEBIND_CHECKPOINT="$PROJECT_ROOT/checkpoints/groundinggpt-aux/imagebind_huge.pth"
fi
export TMPDIR="$PROJECT_ROOT/runs/task_tmp/$MODEL/${MODALITY,,}"
mkdir -p "$TMPDIR"
echo "REC model=$MODEL modality=$MODALITY python=$PYTHON GPU=${CUDA_VISIBLE_DEVICES:-scheduler default}"
exec "$PYTHON" -u "${PYTHON_FLAGS[@]}" scripts/rec_bootstrap.py "$MODEL" --modality "$MODALITY" --resume "$@"
