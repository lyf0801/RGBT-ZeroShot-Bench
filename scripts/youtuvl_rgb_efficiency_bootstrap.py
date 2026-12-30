#!/usr/bin/env python3
"""Verify Youtu-VL's accepted single-modal dependency stack, then measure RGB."""
import importlib.metadata
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_PATHS = [ROOT / '.venvs/youtuvl_zenith/runtime',
                 ROOT / '.venvs/regionreasoner_zenith/runtime',
                 ROOT / '.venvs/egm/lib/python3.12/site-packages']
for path in RUNTIME_PATHS:
    if not path.is_dir():
        raise FileNotFoundError(f'Missing Youtu-VL runtime dependency: {path}')
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), *(str(path) for path in RUNTIME_PATHS)]

accepted_path = ROOT / 'configs/efficiency/youtuvl.json'
expected = json.loads(accepted_path.read_text())['versions']
actual = {name: importlib.metadata.version(name) for name in expected}
if actual != expected:
    raise RuntimeError(f'Youtu-VL runtime differs from accepted RGB: expected={expected}, actual={actual}')

import torch
import torchvision
import transformers
import accelerate
import safetensors
import PIL
from packaging.version import Version
modules = {'torch': torch, 'torchvision': torchvision, 'transformers': transformers,
           'accelerate': accelerate, 'safetensors': safetensors, 'Pillow': PIL}
for name, module in modules.items():
    imported = getattr(module, '__version__', None)
    if name == 'Pillow':
        imported = getattr(PIL, '__version__', imported)
    if Version(imported).base_version != Version(actual[name]).base_version:
        raise RuntimeError(f'Imported {name}={imported} differs from metadata {actual[name]}')
print('Youtu-VL native dependency check: ' + json.dumps(dict(
    python=sys.executable, versions=actual,
    modules={name: module.__file__ for name, module in modules.items()}),
    ensure_ascii=False), flush=True)

entry = ROOT / 'scripts/evaluate_youtuvl_rgb_efficiency.py'
sys.argv = [str(entry), *sys.argv[1:]]
runpy.run_path(str(entry), run_name='__main__')
