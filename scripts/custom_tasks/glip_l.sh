#!/usr/bin/env bash
BENCH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCH_WORKSPACE="$(cd -- "$BENCH_ROOT/../.." && pwd -P)"
set -Eeuo pipefail
MODEL=glip_l
TASK_RUN_ID="${TASK_RUN_ID:-full}"
PYTHON="${PYTHON:-${BENCH_WORKSPACE}/miniconda3/envs/GLIP/bin/python}"
# DataLoader shares tensors through Unix sockets; long scheduler task IDs
# exceed the Unix socket path limit when used as the temporary directory.
export TMPDIR="${GLIP_TMPDIR:-${HOME}/.tmp/glip}"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export PYTHONPATH="$BENCH_ROOT/vendor/glip-runtime:$BENCH_ROOT/adapters/glip:$BENCH_ROOT/scripts:$BENCH_ROOT"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
"$PYTHON" -u scripts/evaluate_glip_official_all.py --model-size l --input-modes rgb --datasets flir m3fd mfad --splits train val test testA testB testC --short-edge 800 --max-edge 1333 --output "$TASK_OUTPUT" "$@"
if [[ " $* " != *" --dry-run "* ]]; then
    echo "Completed: $TASK_OUTPUT/metrics.json (native GLIP schema)"
fi
