"""Portable read-only original Photon wheels and Torch dependency view."""
import runpy,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
packages=[ROOT/'.venvs/moondream31_zenith/runtime',ROOT/'.venvs/egm/lib/python3.12/site-packages']
if sys.version_info[:2]!=(3,12) or any(not p.is_dir() for p in packages):raise RuntimeError('Original Photon Python3.12 dependencies required')
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT),*map(str,packages)]
entry=Path(sys.argv[1]);entry=entry if entry.is_absolute() else ROOT/entry
sys.argv=[str(entry),*sys.argv[2:]];runpy.run_path(str(entry),run_name='__main__')
