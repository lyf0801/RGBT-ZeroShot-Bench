#!/usr/bin/env bash
BENCH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCH_WORKSPACE="$(cd -- "$BENCH_ROOT/../.." && pwd -P)"
set -Eeuo pipefail
MODEL=groundanything
PROJECT_ROOT="${PROJECT_ROOT:-${BENCH_ROOT}}"
PYTHON="${PYTHON:-${BENCH_WORKSPACE}/miniconda3/envs/GroundingAnything/bin/python}"
# SGLang creates Unix-domain IPC sockets below the system temp directory.
# Keep this path short (sun_path is limited to 107 bytes) so
# scheduler task IDs cannot make the socket path exceed the kernel limit.
export TMPDIR="${GROUNDANYTHING_TMPDIR:-${HOME}/.tmp/ga}"
export TMP="$TMPDIR" TEMP="$TMPDIR"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
# A help request must never start a model server.
for arg in "$@"; do
    if [[ "$arg" == -h || "$arg" == --help ]]; then
        exec "$PYTHON" -u scripts/evaluate_groundanything_official.py --help
    fi
done

# GroundAnything uses its official DLM/denoise service and native image processor.
GA_ROOT="$PROJECT_ROOT/vendor/GroundAnything"
GA_CHECKPOINT="$PROJECT_ROOT/checkpoints/groundanything"
GA_PYTHON="$PYTHON"
export PATH="$(dirname "$GA_PYTHON"):$PATH"
GA_BUNDLE="$GA_ROOT/weights/dlm_bundle_custom"
GA_BASE="$GA_ROOT/weights/base_model_custom"
GA_PORT="${GROUNDANYTHING_PORT:-8101}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${HOME}/.cache/pip_groundanything}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${HOME}/.cache/uv_groundanything}"
mkdir -p "$PIP_CACHE_DIR" "$UV_CACHE_DIR"

# Validate input text and any existing prediction prefixes before loading GPUs.
EVAL_ARGS=(--base-url "http://127.0.0.1:$GA_PORT/v1"
  --datasets rgbtvg_flir rgbtvg_m3fd rgbtvg_mfad
  --splits train val test testA testB testC --output "$TASK_OUTPUT")
"$GA_PYTHON" -u scripts/evaluate_groundanything_official.py "${EVAL_ARGS[@]}" "$@" --check-only
for arg in "$@"; do
  [[ "$arg" == --check-only ]] && exit 0
done
# Prevent two local/custom tasks from appending to the same saved predictions.
exec 9>"${TASK_OUTPUT}.lock"
flock -n 9 || { echo "Another task is using $TASK_OUTPUT" >&2; exit 2; }
if [[ -f "${TASK_OUTPUT}.service.log" ]]; then
  cp -- "${TASK_OUTPUT}.service.log" "${TASK_OUTPUT}.service.before_resume.$(date -u +%Y%m%dT%H%M%S).log"
fi

if [[ ! -f "$GA_CHECKPOINT/integrity_verified.json" ]]; then
  echo "Missing verified official GroundAnything weights: $GA_CHECKPOINT" >&2
  exit 2
fi
"$GA_PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
"$GA_PYTHON" "$GA_ROOT/scripts/check_serve_environment.py"

if [[ ! -f "$GA_BUNDLE/checksums.sha256" ]]; then
  mkdir -p "$GA_BASE"
  GA_BASE="$GA_BASE" GA_CHECKPOINT="$GA_CHECKPOINT" "$GA_PYTHON" - <<'PY'
import json, os
from pathlib import Path
base, checkpoint = Path(os.environ['GA_BASE']), Path(os.environ['GA_CHECKPOINT'])
for source in checkpoint.iterdir():
    if source.is_file() and source.name != 'model.safetensors':
        target = base / source.name
        if not target.exists():
            target.symlink_to(source)
template = json.loads((checkpoint/'tokenizer_config.json').read_text())['chat_template']
(base/'chat_template.jinja').write_text(template, encoding='utf-8')
PY
  (cd "$GA_ROOT" && "$GA_PYTHON" -m infer.dlm.build_public_model_bundle \
    --kind dlm --label groundinganything --base "$GA_BASE" \
    --source "$GA_CHECKPOINT" --destination "$GA_BUNDLE")
fi

SERVICE_PID=''
cleanup() {
  if [[ -n "$SERVICE_PID" ]]; then
    kill "$SERVICE_PID" 2>/dev/null || true
    wait "$SERVICE_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT
(cd "$GA_ROOT" && exec "$GA_PYTHON" -u infer/serve_sglang.py \
  --model weights/dlm_bundle_custom --decoder denoise \
  --output "outputs/sglang/custom_${TASK_RUN_ID}" --host 127.0.0.1 \
  --port "$GA_PORT") >"${TASK_OUTPUT}.service.log" 2>&1 &
SERVICE_PID=$!
READY=0
for ((i=0; i<180; i++)); do
  if ! kill -0 "$SERVICE_PID" 2>/dev/null; then
    echo "GroundAnything server exited; inspect ${TASK_OUTPUT}.service.log" >&2
    exit 1
  fi
  if curl --silent --fail "http://127.0.0.1:$GA_PORT/v1/models" >/dev/null; then
    READY=1
    break
  fi
  sleep 5
done
if [[ "$READY" != 1 ]]; then
  echo "GroundAnything server did not become ready; inspect ${TASK_OUTPUT}.service.log" >&2
  exit 1
fi

"$GA_PYTHON" -u scripts/evaluate_groundanything_official.py \
  "${EVAL_ARGS[@]}" "$@"
"$GA_PYTHON" scripts/verify_mllm_zero_shot.py "$TASK_OUTPUT"
echo "Completed: $TASK_OUTPUT/metrics.json"
