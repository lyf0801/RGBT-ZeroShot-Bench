#!/usr/bin/env python3
"""Load the ChatRex environment for diagnostic runs after workspace relocation."""
import importlib.metadata
import os
from pathlib import Path
import runpy
import sys

root = Path(os.environ['PROJECT_ROOT']).resolve()
runtime = root/'.venvs/griffong/runtime'
if not (runtime/'torch/__init__.py').is_file():
    runtime = root/'.venvs/egm/lib/python3.12/site-packages'
paths = [root, root/'scripts', root/'.venvs/chatrex/lib/python3.12/site-packages',
         runtime, root/'.venvs/egm/lib/python3.12/site-packages',
         root/'vendor/ChatRex/chatrex/upn/ops']
for path in paths:
    if not path.is_dir():
        raise FileNotFoundError(f'Missing accepted ChatRex runtime path: {path}')
sys.path[:0] = list(map(str, paths))
expected = {'torch': '2.8.0', 'torchvision': '0.23.0', 'transformers': '4.44.2',
            'timm': '1.0.7', 'mmengine': '0.8.2', 'open-clip-torch': '2.26.1'}
actual = {name: importlib.metadata.version(name) for name in expected}
if actual != expected:
    raise RuntimeError(f'ChatRex runtime differs from accepted RGB versions: {actual}')
import torch
import transformers
if torch.__version__.split('+')[0] != expected['torch'] or transformers.__version__ != expected['transformers']:
    raise RuntimeError('Imported ChatRex packages differ from package metadata')
print(f'ChatRex relocated diagnostic environment: {actual}; torch={torch.__file__}; transformers={transformers.__file__}', flush=True)
entry = root/'scripts/evaluate_chatrex_rgb_efficiency.py'
sys.argv = [str(entry), *sys.argv[1:]]
runpy.run_path(str(entry), run_name='__main__')
