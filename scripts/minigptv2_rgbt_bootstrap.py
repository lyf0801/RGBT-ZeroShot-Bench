"""Portable read-only original MiniGPT-v2 dependency view; avoids migrated venv prefixes."""
import runpy,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
base=ROOT.parents[1]/'miniconda3/envs/pytorch2.3.1'
packages=[ROOT/'.venvs/minigptv2_t_zenith/lib/python3.10/site-packages',base/'lib/python3.10/site-packages']
if sys.version_info[:2]!=(3,10) or any(not p.is_dir() for p in packages):raise RuntimeError('Original MiniGPT-v2 Python3.10 dependencies required')
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT),str(ROOT/'vendor/MiniGPT-4'),*map(str,packages)]
entry=Path(sys.argv[1]);entry=entry if entry.is_absolute() else ROOT/entry
sys.argv=[str(entry),*sys.argv[2:]];runpy.run_path(str(entry),run_name='__main__')
