#!/usr/bin/env python3
"""CogVLM RGB-T uses its existing native venv through normal Python startup."""
import os
from pathlib import Path
import runpy
import sys

root=Path(os.environ.get('PROJECT_ROOT',Path(__file__).resolve().parents[1])).resolve()
if root != Path(__file__).resolve().parents[1]:
    raise ValueError('PROJECT_ROOT must identify this unchanged project tree')
sys.path[:0]=[str(root),str(root/'scripts')]
script=root/'scripts/evaluate_cogvlm_rgbt_zenith.py'
sys.argv=[str(script)]+sys.argv[1:]
runpy.run_path(str(script),run_name='__main__')
