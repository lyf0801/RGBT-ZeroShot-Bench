#!/usr/bin/env python3
"""DeepEyes RGB-T: exact current aligned RGB/T -S dependency overlay, read only."""
import os
from pathlib import Path
import runpy
import sys

root=Path(os.environ.get('PROJECT_ROOT',Path(__file__).resolve().parents[1])).resolve()
if root!=Path(__file__).resolve().parents[1]:raise ValueError('PROJECT_ROOT must identify this project tree')
paths=[root/'.venvs/deepeyes_zenith/runtime',root/'.venvs/regionreasoner_zenith/runtime',root/'.venvs/egm/lib/python3.12/site-packages']
for path in paths:
    if not path.is_dir():raise FileNotFoundError(f'Missing current aligned DeepEyes dependency view: {path}')
sys.path[:0]=[str(root),str(root/'scripts'),*(str(p) for p in paths)]
script=root/'scripts/evaluate_deepeyes_rgbt_zenith.py'
sys.argv=[str(script),*sys.argv[1:]]
runpy.run_path(str(script),run_name='__main__')
