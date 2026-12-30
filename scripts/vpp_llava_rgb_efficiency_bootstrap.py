#!/usr/bin/env python3
"""Validate VPP-LLaVA's original dependency combination and run efficiency."""
import importlib.metadata
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
VPP_SITE = ROOT / '.venvs/vpp_llava/lib/python3.10/site-packages'
BASE_SITE = Path(sys.prefix) / 'lib/python3.10/site-packages'
SOURCE = ROOT / 'vendor/VPP-LLaVA'
for path in (SOURCE, VPP_SITE, BASE_SITE):
    if not path.is_dir():
        raise FileNotFoundError(f'Missing VPP-LLaVA runtime path: {path}')
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(SOURCE),
                str(VPP_SITE), str(BASE_SITE)]

import torch
import torchvision
import transformers
import tokenizers
import accelerate

expected = {
    'torch': '2.3.1+cu121',
    'torchvision': '0.18.1',
    'transformers': '4.37.2',
    'tokenizers': '0.15.1',
    'accelerate': '0.21.0',
}
actual = {name: importlib.metadata.version(name) for name in expected}
for name, version in expected.items():
    if actual[name] != version:
        raise RuntimeError(f'{name}={actual[name]} differs from accepted VPP RGB {version}')
modules = {'torch': torch, 'torchvision': torchvision, 'transformers': transformers,
           'tokenizers': tokenizers, 'accelerate': accelerate}
for name, module in modules.items():
    if getattr(module, '__version__', None) != actual[name]:
        raise RuntimeError(f'Imported {name} version disagrees with metadata')
print('VPP-LLaVA native dependency check: ' + json.dumps(dict(
    python=sys.executable, versions=actual,
    modules={name: module.__file__ for name, module in modules.items()}),
    ensure_ascii=False), flush=True)

entry = ROOT / 'scripts/evaluate_vpp_llava_rgb_efficiency.py'
sys.argv = [str(entry), *sys.argv[1:]]
runpy.run_path(str(entry), run_name='__main__')
