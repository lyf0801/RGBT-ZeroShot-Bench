"""Original Lenna private dependencies, with portable project/base paths only."""
import sys,runpy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
packages=[ROOT/'vendor/Lenna_zenith',ROOT/'.venvs/lenna_zenith/runtime']
if sys.version_info[:2]!=(3,10) or any(not p.is_dir() for p in packages):raise RuntimeError('Original Lenna Python3.10 dependencies required')
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),*[str(p) for p in packages]]
entry=Path(sys.argv[1]);entry=entry if entry.is_absolute() else ROOT/entry
sys.argv=[str(entry),*sys.argv[2:]]
runpy.run_path(str(entry),run_name='__main__')
