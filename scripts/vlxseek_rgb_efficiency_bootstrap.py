#!/usr/bin/env python3
"""Validate the accepted native VLX-Seek dependency stack, then run RGB efficiency."""
import importlib.metadata
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
DEPENDENCIES = [ROOT / 'vendor/VLXSeek_zenith',
                ROOT / '.venvs/vlxseek_zenith/runtime',
                ROOT / '.venvs/egm/lib/python3.12/site-packages']
for path in DEPENDENCIES:
    if not path.is_dir():
        raise FileNotFoundError(f'Missing native VLX-Seek dependency: {path}')
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), *(str(path) for path in DEPENDENCIES)]

import torch
import torchvision
import transformers
from packaging.version import Version

expected = {'torch': '2.8.0', 'torchvision': '0.23.0', 'transformers': '5.13.0'}
actual = {name: importlib.metadata.version(name) for name in
          ('torch', 'torchvision', 'transformers', 'flash-attn', 'timm', 'numpy')}
for name, version in expected.items():
    if Version(actual[name]).base_version != version:
        raise RuntimeError(f'{name} {actual[name]} differs from accepted VLX-Seek RGB runtime {version}')
if Version(torch.__version__).base_version != Version(actual['torch']).base_version:
    raise RuntimeError('Loaded Torch runtime and package metadata disagree')
if transformers.__version__ != actual['transformers']:
    raise RuntimeError('Loaded Transformers runtime and package metadata disagree')
if Path(torch.__file__).parent != ROOT / '.venvs/vlxseek_zenith/runtime/torch':
    raise RuntimeError(f'Unexpected Torch import path: {torch.__file__}')
print('VLX-Seek native dependency check: ' + json.dumps(dict(
    python=sys.executable, versions=actual, torch_file=torch.__file__,
    torchvision_file=torchvision.__file__, transformers_file=transformers.__file__),
    ensure_ascii=False), flush=True)

entry = ROOT / 'scripts/evaluate_vlxseek_rgb_efficiency.py'
sys.argv = [str(entry), *sys.argv[1:]]
runpy.run_path(str(entry), run_name='__main__')
