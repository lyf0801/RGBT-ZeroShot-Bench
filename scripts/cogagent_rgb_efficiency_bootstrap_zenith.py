#!/usr/bin/env python3
"""Reuse the package paths of the CogAgent RGB worker."""
import os
from pathlib import Path
import runpy
import sys

root = Path(os.environ['PROJECT_ROOT']).resolve()
base = Path(os.environ['ZENITH_HOME']) / 'miniconda3/envs/pytorch2.3.1'
paths = [root, root / 'scripts', root / '.venvs/cogagent_zenith/runtime',
         base / 'lib/python3.10/site-packages']
for path in paths:
    if not path.is_dir():
        raise FileNotFoundError(f'Missing original CogAgent RGB dependency path: {path}')
sys.path[:0] = [str(path) for path in paths]
script = root / 'scripts/evaluate_cogagent_rgb_efficiency.py'
sys.argv = [str(script), *sys.argv[1:]]
runpy.run_path(str(script), run_name='__main__')
