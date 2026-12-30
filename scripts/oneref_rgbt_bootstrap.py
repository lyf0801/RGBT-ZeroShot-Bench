"""Original OneRef Python3.10 packages, relocated without changing shared envs."""
import runpy,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if sys.version_info[:2]!=(3,10):raise RuntimeError('Original OneRef Python3.10 required')
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT)]
from oneref_rgbt_dependencies import package_view
packages=package_view(ROOT);base=ROOT.parents[1]/'miniconda3/envs/pytorch2.3.1/lib/python3.10/site-packages'
if not base.is_dir():raise FileNotFoundError(base)
sys.path[2:2]=[str(packages),str(base)]
print('[OneRef RGB-T dependencies] '+str(packages),flush=True)
entry=Path(sys.argv[1]);entry=entry if entry.is_absolute() else ROOT/entry
sys.argv=[str(entry),*sys.argv[2:]];runpy.run_path(str(entry),run_name='__main__')
