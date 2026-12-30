#!/usr/bin/env python3
"""Resolve existing Artemis dependencies for the isolated RGB-T evaluator."""
import os
from pathlib import Path
import runpy
import sys

root = Path(os.environ['ZENITH_PROJECT_ROOT']).resolve()
paths = [root, root/'scripts', root/'vendor/Artemis_zenith/qwen_vl_utils',
         root/'.venvs/artemis_zenith/runtime', root/'.venvs/egm/lib/python3.12/site-packages']
for path in paths:
    if not path.is_dir():
        raise FileNotFoundError(f'Missing validated Artemis dependency: {path}')
sys.path[:0] = [str(path) for path in paths]
script = root/'scripts/evaluate_artemis_rgbt_zenith.py'
sys.argv = [str(script)] + sys.argv[1:]
runpy.run_path(str(script), run_name='__main__')
