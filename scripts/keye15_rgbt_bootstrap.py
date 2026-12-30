"""Use exactly the existing aligned Keye dependency view; no environment edits."""
import sys,runpy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
packages=[ROOT/'.venvs/keye15_zenith/runtime',ROOT/'.venvs/regionreasoner_zenith/runtime',ROOT/'.venvs/egm/lib/python3.12/site-packages']
if any(not p.is_dir() for p in packages):raise FileNotFoundError(packages)
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),*[str(p) for p in packages]]
entry=Path(sys.argv[1]);entry=entry if entry.is_absolute() else ROOT/entry
sys.argv=[str(entry),*sys.argv[2:]]
runpy.run_path(str(entry),run_name='__main__')
