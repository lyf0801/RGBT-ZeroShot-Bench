"""Read-only original LocateAnything Python3.10 package view, on either mount."""
import runpy,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if sys.version_info[:2]!=(3,10):raise RuntimeError('Original LocateAnything Python3.10 required')
base=ROOT.parents[1]/'miniconda3/envs/pytorch2.3.1'
packages=[ROOT/'.venvs/locateanything_t_zenith/lib/python3.10/site-packages',base/'lib/python3.10/site-packages']
if not all(p.is_dir() for p in packages):raise FileNotFoundError(packages)
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT),*[str(p) for p in packages]]
entry=Path(sys.argv[1]);entry=entry if entry.is_absolute() else ROOT/entry
sys.argv=[str(entry),*sys.argv[2:]];runpy.run_path(str(entry),run_name='__main__')
