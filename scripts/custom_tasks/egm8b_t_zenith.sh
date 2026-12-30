#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=egm8b
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
PYTHON="${PYTHON:-$PROJECT_ROOT/.venvs/egm_t_zenith/bin/python}"
ZENITH_HOME="$(cd "$PROJECT_ROOT/../.." && pwd)"
export ZENITH_HOME
unset PYTHONHOME PYTHONPATH
export PYTHONPATH="$PROJECT_ROOT"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/egm8b/$TASK_RUN_ID}"
export PATH="$(dirname "$PYTHON"):$PATH"
# Keep the temporary directory short for Unix socket paths.
export TMPDIR="${EGM_TMPDIR:-$ZENITH_HOME/.tmp/egm_t_$$}"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export HF_HOME="${EGM_HF_HOME:-$ZENITH_HOME/.cache/huggingface_egm}"
export XDG_CACHE_HOME="${EGM_CACHE_HOME:-$ZENITH_HOME/.cache/egm_t_zenith}"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export FLASHINFER_WORKSPACE_BASE="$XDG_CACHE_HOME/flashinfer"
export PYTHONNOUSERSITE=1
export NO_PROXY="127.0.0.1,localhost,0.0.0.0,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
# A help request must never start a model server.
for arg in "$@"; do
    if [[ "$arg" == -h || "$arg" == --help ]]; then
        exec "$PYTHON" -u scripts/evaluate_egm_thermal_zenith.py --help
    fi
done
exec 9>"${TASK_OUTPUT}.launcher.lock"
flock -n 9 || { echo "Another EGM thermal launcher owns this output: $TASK_OUTPUT" >&2; exit 2; }
mkdir -p "$HF_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
CHECKPOINT="${EGM_CHECKPOINT:-$PROJECT_ROOT/checkpoints/egm-8b}"
PORT="${EGM_PORT:-8138}"
if [[ ! -f "$CHECKPOINT/integrity_verified.json" ]]; then
  echo "Missing verified EGM-8B weights: $CHECKPOINT; see docs/model-setup.md for the model assets" >&2
  exit 2
fi
"$PYTHON" -c 'from importlib.metadata import version; assert version("sglang") == "0.5.5", version("sglang")'
# Do not accidentally attach to a different user's server on the same port.
"$PYTHON" - "$PORT" <<'PY'
import socket, sys
with socket.socket() as sock:
    sock.bind(('127.0.0.1', int(sys.argv[1])))
PY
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
# Native upstream engine and settings; DP=1 adapts its 8-GPU example to one GPU.
# setsid confines cleanup to this task's own server and children.
(cd "$PROJECT_ROOT/vendor/EGM" && exec setsid "$PYTHON" -u -m sglang.launch_server \
  --model-path "$CHECKPOINT" --served-model-name egm8b \
  --chat-template "$CHECKPOINT/chat_template.jinja" \
  --host 127.0.0.1 --port "$PORT" --nnodes 1 --node-rank 0 \
  --dp-size 1 --tp-size 1 --dtype auto --mem-fraction-static 0.8 \
  --random-seed 42) >"${TASK_OUTPUT}.service.log" 2>&1 &
SERVICE_PID=$!
READY=0
for ((i=0; i<240; i++)); do
  if ! kill -0 "$SERVICE_PID" 2>/dev/null; then
    echo "EGM server exited: ${TASK_OUTPUT}.service.log" >&2
    tail -60 "${TASK_OUTPUT}.service.log" >&2
    exit 1
  fi
  if curl --noproxy '*' --max-time 3 --silent --fail "http://127.0.0.1:$PORT/health" >/dev/null; then
    READY=1
    break
  fi
  sleep 5
done
if [[ "$READY" != 1 ]]; then
  echo "EGM startup timed out: ${TASK_OUTPUT}.service.log" >&2
  exit 1
fi
curl --noproxy '*' --max-time 30 --silent --fail "http://127.0.0.1:$PORT/get_server_info" >"${TASK_OUTPUT}.server_info.json"
"$PYTHON" -u scripts/evaluate_egm_thermal_zenith.py \
  --base-url "http://127.0.0.1:$PORT/v1" --model-path "$CHECKPOINT" \
  --datasets rgbtvg_flir rgbtvg_m3fd rgbtvg_mfad \
  --splits train val test testA testB testC --resume --output "$TASK_OUTPUT" "$@"

echo "Completed: $TASK_OUTPUT/metrics.json"
