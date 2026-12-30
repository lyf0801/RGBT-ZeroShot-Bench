#!/usr/bin/env python3
"""Reuse the original CoVLM RGB worker's read-only dependency paths and order."""
import os
from pathlib import Path
import runpy
import sys

root = Path(__file__).resolve().parents[1]
if Path(os.environ['ZENITH_PROJECT_ROOT']).resolve() != root:
    raise ValueError('Use the launcher from this project tree')
paths = [root / 'vendor/CoVLM_zenith/transformers/src',
         root / 'vendor/CoVLM_zenith/YOLOX', root / 'vendor/CoVLM_zenith',
         root / '.venvs/covlm_zenith/runtime', root / '.venvs/lenna_zenith/runtime']
for path in paths:
    if not path.is_dir():
        raise FileNotFoundError(path)
sys.path[:0] = [str(root / 'scripts')] + list(map(str, paths))
entry = root / 'scripts/evaluate_covlm_rgb_efficiency.py'
sys.argv[0] = str(entry)
runpy.run_path(str(entry), run_name='__main__')
