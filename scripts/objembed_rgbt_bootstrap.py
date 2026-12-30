"""Use the existing read-only ObjEmbed dependency view on either home mount."""
import runpy,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if sys.version_info[:2]!=(3,12):raise RuntimeError('ObjEmbed native Python3.12 required')
packages=ROOT/'.venvs/objembed_t_zenith/runtime'
if not packages.is_dir():raise FileNotFoundError(packages)
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT),str(packages)]
entry=Path(sys.argv[1]);entry=entry if entry.is_absolute() else ROOT/entry
sys.argv=[str(entry),*sys.argv[2:]];runpy.run_path(str(entry),run_name='__main__')
