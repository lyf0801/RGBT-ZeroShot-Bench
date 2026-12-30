"""Use the unchanged IoU-PD single-modal dependency view, relocatable to either host."""
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT/'.venvs/ioupd_zenith/runtime',ROOT/'.venvs/egm/lib/python3.12/site-packages']:
    if not path.is_dir():
        raise FileNotFoundError(path)
sys.path[:0] = [str(ROOT),str(ROOT/'scripts'),
    str(ROOT/'.venvs/ioupd_zenith/runtime'),str(ROOT/'.venvs/egm/lib/python3.12/site-packages')]
entry = Path(sys.argv[1])
if not entry.is_absolute():
    entry = ROOT/entry
sys.argv = [str(entry),*sys.argv[2:]]
runpy.run_path(str(entry),run_name='__main__')
