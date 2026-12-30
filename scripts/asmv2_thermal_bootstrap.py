#!/usr/bin/env python3
"""Use the original ASMv2 venv packages and Torch base without changing either."""
import os
from pathlib import Path
import runpy
import sys

root = Path(os.environ['PROJECT_ROOT']).resolve()
base = Path(os.environ['ASM_PYTHON_BASE']).resolve()
paths = [root, root/'scripts', root/'.venvs/asmv2/lib/python3.10/site-packages',
         base/'lib/python3.10/site-packages']
for path in paths:
    if not path.is_dir():
        raise FileNotFoundError(f'Missing original ASMv2 dependency: {path}')
sys.path[:0] = [str(path) for path in paths]
script = root/'scripts/evaluate_asmv2_thermal.py'
sys.argv = [str(script)] + sys.argv[1:]
runpy.run_path(str(script), run_name='__main__')
