#!/usr/bin/env bash
BENCH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
set -Eeuo pipefail
cd ${BENCH_ROOT}
export PIP_CACHE_DIR=${HOME}/.cache/pip
export TMPDIR=$PWD/runs/setup_ferret
export HF_HOME=${HOME}/.cache/huggingface_ferret
mkdir -p "$TMPDIR"
SETUP_PYTHON=$PWD/.venvs/egm/bin/python
"$SETUP_PYTHON" scripts/install_ferret_environment.py
"$SETUP_PYTHON" scripts/download_verified_hf.py lmsys/vicuna-13b-v1.3 checkpoints/vicuna-13b-v1.3 --revision 6566e9cb1787585d1147dcf4f9bc48f29e1328d2 --workers 12 --direct-cdn
"$SETUP_PYTHON" scripts/download_ferret_delta.py
.venvs/ferret/bin/python scripts/merge_ferret.py
.venvs/ferret/bin/python scripts/evaluate_ferret.py --output runs/ferret_preflight --check-only
