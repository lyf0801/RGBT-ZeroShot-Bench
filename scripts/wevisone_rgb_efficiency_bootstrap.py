#!/usr/bin/env python3
"""Verify and select the WeVisOne runtime."""
import importlib.metadata
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(sys.prefix)
RUNTIME = ROOT / '.venvs/wevisone_zenith/runtime'
EGM_SITE = ROOT / '.venvs/egm/lib/python3.12/site-packages'
paths = [ROOT, ROOT / 'scripts', RUNTIME, BASE / 'lib/python3.12/site-packages', EGM_SITE]
for path in paths:
    if not path.is_dir():
        raise FileNotFoundError(f'Missing WeVisOne runtime path: {path}')
sys.path[:0] = list(map(str, paths))

accepted_path = ROOT / 'configs/efficiency/wevisone.json'
accepted = json.loads(accepted_path.read_text())
expected = accepted['versions']
actual = {name: importlib.metadata.version(name) for name in expected}
if actual != expected:
    raise RuntimeError(f'WeVisOne runtime differs from accepted RGB: expected={expected}, actual={actual}')

import torch
import torchaudio
import torchvision
import transformers
import accelerate
import safetensors
import PIL
from packaging.version import Version
modules = {'torch': torch, 'torchvision': torchvision, 'transformers': transformers,
           'torchaudio': torchaudio, 'accelerate': accelerate,
           'safetensors': safetensors, 'Pillow': PIL}
if Version(torchaudio.__version__).base_version != Version(torch.__version__).base_version:
    raise RuntimeError(f'Torchaudio {torchaudio.__version__} does not match Torch {torch.__version__}')
for name, module in modules.items():
    version = getattr(module, '__version__', None)
    if name == 'Pillow':
        version = getattr(PIL, '__version__', version)
    if name == 'torchaudio':
        continue
    if Version(version).base_version != Version(actual[name]).base_version:
        raise RuntimeError(f'Imported {name} version {version} differs from metadata {actual[name]}')
print('WeVisOne native dependency check: ' + json.dumps(dict(
    python=sys.executable, versions=actual,
    modules={name: module.__file__ for name, module in modules.items()}),
    ensure_ascii=False), flush=True)

entry = ROOT / 'scripts/evaluate_wevisone_rgb_efficiency.py'
sys.argv = [str(entry), *sys.argv[1:]]
runpy.run_path(str(entry), run_name='__main__')
