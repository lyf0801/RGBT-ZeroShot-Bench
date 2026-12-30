#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=groundingpi
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="$(cd "$PROJECT_ROOT/../.." && pwd)"
PYTHON="$PROJECT_ROOT/.venvs/groundingpi_t_zenith/bin/python"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/groundingpi/$TASK_RUN_ID}"
unset PYTHONHOME PYTHONPATH
export PYTHONPATH="$PROJECT_ROOT/vendor/GroundingPI/vendor/transformers/src:$PROJECT_ROOT"
export PATH="$(dirname "$PYTHON"):$PATH"
export TMPDIR="$ZENITH_HOME/.tmp/groundingpi_t"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export HF_HOME="$ZENITH_HOME/.cache/huggingface_groundingpi_t"
export XDG_CACHE_HOME="$ZENITH_HOME/.cache/groundingpi_t"
export TORCH_HOME="$XDG_CACHE_HOME/torch" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export IMAGE_MAX_TOKEN_NUM=512
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
# A help request must never start a model server.
for arg in "$@"; do
    if [[ "$arg" == -h || "$arg" == --help ]]; then
        exec "$PYTHON" -u scripts/evaluate_groundingpi_thermal_zenith.py --help
    fi
done
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TORCHINDUCTOR_CACHE_DIR"
PI_ROOT="$PROJECT_ROOT/vendor/GroundingPI"
CHECKPOINT="$PROJECT_ROOT/checkpoints/groundingpi"
PORT="${GROUNDINGPI_PORT:-8142}"
EVAL_ARGS=(--base-url "http://127.0.0.1:$PORT/v1" --checkpoint "$CHECKPOINT" --output "$TASK_OUTPUT" --resume)
"$PYTHON" -u scripts/evaluate_groundingpi_thermal_zenith.py "${EVAL_ARGS[@]}" "$@" --check-only
for arg in "$@"; do
  [[ "$arg" == --check-only ]] && exit 0
done
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Output already in use: $TASK_OUTPUT" >&2; exit 2; }
"$PYTHON" - "$PORT" <<'PY'
import socket, sys
with socket.socket() as sock:
    sock.bind(('127.0.0.1', int(sys.argv[1])))
PY
if [[ -f "${TASK_OUTPUT}.service.log" ]]; then
  cp "${TASK_OUTPUT}.service.log" "${TASK_OUTPUT}.service.before_resume.$(date -u +%Y%m%dT%H%M%S).log"
fi
SERVICE_PID=''
cleanup() {
  if [[ -n "$SERVICE_PID" ]]; then
    kill -- "-$SERVICE_PID" 2>/dev/null || true
    for ((j=0; j<10; j++)); do
      kill -0 -- "-$SERVICE_PID" 2>/dev/null || break
      sleep 0.2
    done
    kill -KILL -- "-$SERVICE_PID" 2>/dev/null || true
    wait "$SERVICE_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
# The official native reference server, with its supported SDPA backend.
# All model/processor/chat-template/generation code remains upstream.
(cd "$PI_ROOT" && exec setsid "$PYTHON" -u -m infer.serve_vlm \
  --model weights/vlm --host 127.0.0.1 --port "$PORT" --served-model-name groundingpi \
  --device cuda:0 --dtype bfloat16 --attn-implementation sdpa --non-thinking \
  --max-images 1 --max-new-tokens 8192 --temperature 0 --top-p 1 --top-k 0 \
  --repetition-penalty 1 --max-model-len 16384) >"${TASK_OUTPUT}.service.log" 2>&1 &
SERVICE_PID=$!
READY=0
for ((i=0; i<180; i++)); do
  if ! kill -0 "$SERVICE_PID" 2>/dev/null; then
    echo "GroundingPI server exited: ${TASK_OUTPUT}.service.log" >&2
    tail -60 "${TASK_OUTPUT}.service.log" >&2
    exit 1
  fi
  if curl --noproxy '*' --max-time 3 --silent --fail "http://127.0.0.1:$PORT/health" >"${TASK_OUTPUT}.health.json.tmp"; then
    mv "${TASK_OUTPUT}.health.json.tmp" "${TASK_OUTPUT}.health.json"
    READY=1
    break
  fi
  sleep 5
done
[[ "$READY" == 1 ]] || { echo "GroundingPI startup timed out" >&2; exit 1; }
"$PYTHON" -u scripts/evaluate_groundingpi_thermal_zenith.py "${EVAL_ARGS[@]}" "$@"
"$PYTHON" scripts/verify_mllm_zero_shot.py "$TASK_OUTPUT"
echo "Completed: $TASK_OUTPUT/metrics.json"
