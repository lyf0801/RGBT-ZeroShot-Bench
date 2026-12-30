"""Unchanged LOCUS dependency view via portable Python3.12 -S."""
import runpy,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if sys.version_info[:2]!=(3,12):raise RuntimeError('Original GroundingAnything Python3.12 required')
packages=[ROOT/'.venvs/locus_zenith/runtime',ROOT/'.venvs/glm46v_zenith/runtime',ROOT/'.venvs/egm/lib/python3.12/site-packages']
if any(not p.is_dir() for p in packages):raise FileNotFoundError(packages)
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT),str(ROOT/'vendor/LOCUS_zenith'),*[str(p) for p in packages]]
entry=Path(sys.argv[1]);entry=entry if entry.is_absolute() else ROOT/entry
sys.argv=[str(entry),*sys.argv[2:]];runpy.run_path(str(entry),run_name='__main__')
