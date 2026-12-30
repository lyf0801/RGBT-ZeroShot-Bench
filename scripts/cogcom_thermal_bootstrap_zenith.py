#!/usr/bin/env python3
"""Reuse the original CogCoM RGB runtime and packages, without environment edits."""
import os
from pathlib import Path
import runpy
import sys

root = Path(os.environ['PROJECT_ROOT']).resolve()
base = Path(os.environ['COGCOM_PYTHON_BASE']).resolve()
paths = [root, root/'scripts', root/'.venvs/cogcom_zenith/runtime',
         base/'lib/python3.10/site-packages']
for path in paths:
    if not path.is_dir():
        raise FileNotFoundError(f'Missing original CogCoM dependency: {path}')
sys.path[:0] = [str(path) for path in paths]
script = root/'scripts/evaluate_cogcom_thermal.py'
sys.argv = [str(script)] + sys.argv[1:]
runpy.run_path(str(script), run_name='__main__')
