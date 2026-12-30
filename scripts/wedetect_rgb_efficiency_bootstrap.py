#!/usr/bin/env python3
"""Select and verify the accepted WeDetect RGB dependency view."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from rgbt_native_bootstrap_zenith import wedetect_dependencies

accepted_path = ROOT / 'configs/efficiency/wedetect.json'
accepted = json.loads(accepted_path.read_text())
source_hashes = accepted['source_sha256']
for relative, expected in source_hashes.items():
    digest = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
    if digest != expected:
        raise RuntimeError(f'Accepted WeDetect RGB source changed: {relative}')

dependencies = [wedetect_dependencies(), ROOT / '.venvs/egm/lib/python3.12/site-packages']
vendor = ROOT / 'vendor/WeDetect'
sys.path[:0] = [str(vendor), *(str(path) for path in dependencies)]
import torch
import torchvision
import transformers
import timm
import accelerate

modules = {'torch': torch, 'torchvision': torchvision, 'transformers': transformers,
           'timm': timm, 'accelerate': accelerate}
actual = {name: importlib.metadata.version(name) for name in modules}
expected = accepted['runtime_versions']
if actual != expected:
    raise RuntimeError(f'WeDetect runtime differs from accepted RGB: expected={expected}, actual={actual}')
print('WeDetect native dependency check: ' + json.dumps(dict(
    python=sys.executable, versions=actual,
    modules={name: module.__file__ for name, module in modules.items()}),
    ensure_ascii=False), flush=True)

entry = ROOT / 'scripts/evaluate_wedetect_rgb_efficiency.py'
sys.argv = [str(entry), *sys.argv[1:]]
runpy.run_path(str(entry), run_name='__main__')
