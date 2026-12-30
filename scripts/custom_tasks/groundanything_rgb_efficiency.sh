#!/usr/bin/env bash
set -Eeuo pipefail
MODEL=groundanything_rgb_efficiency
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ZENITH_HOME="$(cd "$PROJECT_ROOT/../.." && pwd)"
PYTHON="${PYTHON:-$ZENITH_HOME/miniconda3/envs/GroundingAnything/bin/python3.12}"
TASK_RUN_ID="${TASK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME:-worker}_$$}"
TASK_OUTPUT="${TASK_OUTPUT:-$PROJECT_ROOT/runs/efficiency_rgb/groundanything/$TASK_RUN_ID}"
GA_ROOT="$PROJECT_ROOT/vendor/GroundAnything"
GA_PORT="${GROUNDANYTHING_PORT:-8161}"
GA_BUNDLE="$GA_ROOT/weights/dlm_bundle_custom"
export PYTHONHOME="$ZENITH_HOME/miniconda3/envs/GroundingAnything" PATH="$(dirname "$PYTHON"):$PATH"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
TMPDIR="${GROUNDANYTHING_TMPDIR:-$ZENITH_HOME/.tmp/ga_efficiency}"
export TMPDIR TMP="$TMPDIR" TEMP="$TMPDIR"
export XDG_CACHE_HOME="$ZENITH_HOME/.cache/groundanything_efficiency" HF_HOME="$ZENITH_HOME/.cache/huggingface_groundanything"
NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}"
export NO_PROXY no_proxy="$NO_PROXY"
# Help and invalid arguments must never launch a background server.
if (( $# )); then
    case "$1" in
        -h|--help) exec "$PYTHON" "$PROJECT_ROOT/scripts/evaluate_groundanything_rgb_efficiency.py" --help ;;
        *) echo "GroundAnything efficiency takes no launcher arguments. Use --help for details." >&2; exit 2 ;;
    esac
fi
source "$SCRIPT_DIR/common.sh"
mkdir -p "$TASK_OUTPUT"
"$PYTHON" "$GA_ROOT/scripts/check_serve_environment.py"
SERVICE_PID=''
cleanup(){ [[ -n "$SERVICE_PID" ]] && { kill -- "-$SERVICE_PID" 2>/dev/null || true; wait "$SERVICE_PID" 2>/dev/null || true; }; }
trap cleanup EXIT
(cd "$GA_ROOT" && exec setsid "$PYTHON" -u infer/serve_sglang.py --model weights/dlm_bundle_custom --decoder denoise --output "outputs/sglang/efficiency_${TASK_RUN_ID}_$$" --host 127.0.0.1 --port "$GA_PORT") >"${TASK_OUTPUT}.service.log" 2>&1 &
SERVICE_PID=$!
READY=0
for ((i=0;i<180;i++)); do
  if ! kill -0 "$SERVICE_PID" 2>/dev/null; then tail -60 "${TASK_OUTPUT}.service.log"; exit 1; fi
  if curl --noproxy '*' --max-time 3 --silent --fail "http://127.0.0.1:$GA_PORT/v1/models" >/dev/null; then READY=1; break; fi
  sleep 5
done
[[ "$READY" == 1 ]] || { echo "GroundAnything server startup timed out: ${TASK_OUTPUT}.service.log"; exit 1; }
# Return to Bash so the EXIT trap can shut down this run's server.
"$PYTHON" -u "$PROJECT_ROOT/scripts/evaluate_groundanything_rgb_efficiency.py" --base-url "http://127.0.0.1:$GA_PORT/v1" --output "$TASK_OUTPUT"
