"""Portable view of unchanged Kosmos-2 4.38.2 and original Torch2.3.1 dependencies."""
import sys,runpy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
base=ROOT.parents[1]/'miniconda3/envs/pytorch2.3.1'
packages=[ROOT/'.venvs/kosmos2/lib/python3.10/site-packages',base/'lib/python3.10/site-packages']
if sys.version_info[:2]!=(3,10) or any(not p.is_dir() for p in packages):raise RuntimeError('Original Kosmos Python3.10 dependencies required')
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),*[str(p) for p in packages]]
entry=Path(sys.argv[1]);entry=entry if entry.is_absolute() else ROOT/entry
sys.argv=[str(entry),*sys.argv[2:]]
runpy.run_path(str(entry),run_name='__main__')
