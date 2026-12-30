#!/usr/bin/env python3
"""Load original ChatRex packages, relocating only old absolute pth paths."""
import os
from pathlib import Path
import runpy
import sys

root = Path(os.environ['PROJECT_ROOT']).resolve()
runtime = root/'.venvs/griffong/runtime'
# The overlay is made entirely of links into egm. A copied host may retain
# broken old-prefix links, including dist-info directories. Exclude that
# broken search path rather than changing its links or dependency versions.
if not (runtime/'torch/__init__.py').is_file():
    runtime = root/'.venvs/egm/lib/python3.12/site-packages'
paths = [root, root/'scripts', root/'.venvs/chatrex/lib/python3.12/site-packages',
         runtime, root/'vendor/ChatRex/chatrex/upn/ops']
for path in paths:
    if not path.is_dir():
        raise FileNotFoundError(f'Missing original ChatRex dependency: {path}')
sys.path[:0] = [str(path) for path in paths]
script = root/'scripts/evaluate_chatrex_thermal.py'
sys.argv = [str(script)] + sys.argv[1:]
runpy.run_path(str(script), run_name='__main__')
