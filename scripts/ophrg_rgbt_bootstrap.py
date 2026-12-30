"""Portable, read-only view of the original OP-HRG thermal dependencies."""
import runpy,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if sys.version_info[:2]!=(3,12):raise RuntimeError('Original Python3.12 required')
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT)]
from ophrg_rgbt_dependencies import package_views
packages=package_views(ROOT)
sys.path[2:2]=[str(p) for p in packages]
print('[OP-HRG RGB-T dependencies] '+','.join(str(p) for p in packages),flush=True)
entry=Path(sys.argv[1]);entry=entry if entry.is_absolute() else ROOT/entry
sys.argv=[str(entry),*sys.argv[2:]];runpy.run_path(str(entry),run_name='__main__')
