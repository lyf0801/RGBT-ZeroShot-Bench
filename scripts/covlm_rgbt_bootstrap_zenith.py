#!/usr/bin/env python3
"""CoVLM RGB-T: existing single-modal read-only relocated dependency view."""
import os
from pathlib import Path
import runpy
import sys

root = Path(os.environ.get('PROJECT_ROOT', Path(__file__).resolve().parents[1])).resolve()
if root != Path(__file__).resolve().parents[1]:
    raise ValueError('PROJECT_ROOT must identify this project tree')
paths = [root/'vendor/CoVLM_zenith/transformers/src', root/'vendor/CoVLM_zenith/YOLOX',
         root/'vendor/CoVLM_zenith', root/'.venvs/covlm_zenith/runtime',
         root/'.venvs/lenna_zenith/runtime']
for path in paths:
    if not path.is_dir():
        raise FileNotFoundError(f'Missing relocated dependency directory: {path}')
sys.path[:0] = [str(root/'scripts'), str(root)] + [str(path) for path in paths]
script = root/'scripts/evaluate_covlm_rgbt_zenith.py'
sys.argv = [str(script)] + sys.argv[1:]
runpy.run_path(str(script), run_name='__main__')
