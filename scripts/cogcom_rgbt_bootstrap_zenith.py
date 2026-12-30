#!/usr/bin/env python3
"""Reuse original CogCoM dependencies for isolated RGB-T evaluation."""
import os
from pathlib import Path
import runpy
import sys

root = Path(os.environ['PROJECT_ROOT']).resolve()
base = Path(os.environ['COGCOM_PYTHON_BASE']).resolve()
paths = [root/'.venvs/cogcom_zenith/runtime', base/'lib/python3.10/site-packages',
         root/'scripts', root]
for path in paths:
    if not path.is_dir():
        raise FileNotFoundError(f'Missing original CogCoM dependency: {path}')
sys.path[:0] = [str(path) for path in paths]
import datasets as hf_datasets
if not hasattr(hf_datasets, 'load_dataset'):
    raise ImportError('Expected original CogCoM Hugging Face datasets package')
script = root/'scripts/evaluate_cogcom_rgbt_zenith.py'
sys.argv = [str(script)] + sys.argv[1:]
runpy.run_path(str(script), run_name='__main__')
