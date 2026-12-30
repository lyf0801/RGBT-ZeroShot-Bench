#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=groundanything
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="$(cd "$PROJECT_ROOT/../.." && pwd)"
PYTHON="${PYTHON:-$ZENITH_HOME/miniconda3/envs/GroundingAnything/bin/python3.12}"
TASK_RUN_ID="${TASK_RUN_ID:-full}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/custom_official_t/groundanything/$TASK_RUN_ID}"
export PYTHONHOME="$ZENITH_HOME/miniconda3/envs/GroundingAnything"
export PATH="$(dirname "$PYTHON"):$PATH"
export PYTHONPATH="$PROJECT_ROOT"
export PYTHONNOUSERSITE=1
export TMPDIR="$ZENITH_HOME/.tmp/ga_t"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export XDG_CACHE_HOME="$ZENITH_HOME/.cache/groundanything_t_zenith"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export FLASHINFER_WORKSPACE_BASE="$XDG_CACHE_HOME/flashinfer"
export HF_HOME="$ZENITH_HOME/.cache/huggingface_groundanything"
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"
source "$SCRIPT_DIR/common.sh"
# A help request must never start a model server.
for arg in "$@"; do
    if [[ "$arg" == -h || "$arg" == --help ]]; then
        exec "$PYTHON" -u scripts/evaluate_groundanything_thermal_zenith.py --help
    fi
done
GA_ROOT="$PROJECT_ROOT/vendor/GroundAnything"
GA_PORT="${GROUNDANYTHING_PORT:-8141}"
EVAL_ARGS=(--base-url "http://127.0.0.1:$GA_PORT/v1" --datasets rgbtvg_flir rgbtvg_m3fd rgbtvg_mfad --splits train val test testA testB testC --resume --output "$TASK_OUTPUT")
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo 'Output already owned by another task'; exit 2; }
"$PYTHON" -u scripts/evaluate_groundanything_thermal_zenith.py "${EVAL_ARGS[@]}" "$@" --check-only
for arg in "$@"; do [[ "$arg" == --check-only ]] && exit 0; done
"$PYTHON" "$GA_ROOT/scripts/check_serve_environment.py"
"$PYTHON" - "$GA_PORT" <<'CHECKPORT'
import socket,sys
with socket.socket() as s:s.bind(('127.0.0.1',int(sys.argv[1])))
CHECKPORT
SERVICE_PID=''
cleanup() {
 if [[ -n "$SERVICE_PID" ]]; then
  kill -- "-$SERVICE_PID" 2>/dev/null || true
  sleep 2
  kill -KILL -- "-$SERVICE_PID" 2>/dev/null || true
  wait "$SERVICE_PID" 2>/dev/null || true
 fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
(cd "$GA_ROOT" && exec setsid "$PYTHON" -u infer/serve_sglang.py --model weights/dlm_bundle_custom --decoder denoise --output "outputs/sglang/thermal_${TASK_RUN_ID}_$$" --host 127.0.0.1 --port "$GA_PORT") >"${TASK_OUTPUT}.service.log" 2>&1 &
SERVICE_PID=$!
READY=0
for ((i=0;i<180;i++)); do
 if ! kill -0 "$SERVICE_PID" 2>/dev/null; then tail -60 "${TASK_OUTPUT}.service.log"; exit 1; fi
 if curl --noproxy '*' --max-time 3 --silent --fail "http://127.0.0.1:$GA_PORT/v1/models" >/dev/null; then READY=1;break;fi
 sleep 5
done
[[ "$READY" == 1 ]] || { echo "Server startup timed out: ${TASK_OUTPUT}.service.log";exit 1; }
"$PYTHON" -u scripts/evaluate_groundanything_thermal_zenith.py "${EVAL_ARGS[@]}" "$@"
"$PYTHON" scripts/verify_mllm_zero_shot.py "$TASK_OUTPUT"
echo "Completed: $TASK_OUTPUT/metrics.json"
