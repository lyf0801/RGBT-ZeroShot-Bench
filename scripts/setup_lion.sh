#!/usr/bin/env bash
BENCH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BENCH_WORKSPACE="$(cd -- "$BENCH_ROOT/../.." && pwd -P)"
set -Eeuo pipefail
cd "${BENCH_ROOT}"
export PIP_CACHE_DIR=${HOME}/.cache/pip
export TMPDIR="$PWD/runs/lion_setup/tmp"
export HF_HOME=${HOME}/.cache/huggingface_lion
mkdir -p "$TMPDIR" configs/environments
if [[ ! -x .venvs/lion/bin/python ]]; then
  "${BENCH_WORKSPACE}/miniconda3/envs/pytorch2.3.1/bin/python" -m venv --system-site-packages .venvs/lion
fi
PY=.venvs/lion/bin/python
"$PY" -m pip install --index-url https://pypi.org/simple 'transformers==4.42.4' 'huggingface-hub==0.25.2' 'timm==0.4.12' 'fairscale==0.4.4' 'omegaconf==2.3.0' 'einops==0.8.0' 'accelerate==0.32.1' 'peft==0.11.1' icecream sentencepiece
"$PY" scripts/download_lion.py
