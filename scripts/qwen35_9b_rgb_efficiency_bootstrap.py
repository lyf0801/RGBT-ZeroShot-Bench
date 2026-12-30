"""Use the validated read-only Qwen3.5 dependency overlays."""
import runpy, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if sys.version_info[:2]!=(3,12): raise RuntimeError('Qwen3.5-9B RGB efficiency requires Python 3.12')
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT)]
from qwen35_rgbt_dependencies import package_views
packages=package_views(ROOT)
sys.path[2:2]=[str(p) for p in packages]
import importlib.metadata, torch
versions={n:importlib.metadata.version(n) for n in ('torch','transformers','accelerate','Pillow')}
expected={'torch':'2.8.0','transformers':'5.9.0','accelerate':'1.10.1','Pillow':'12.3.0'}
if versions!=expected or torch.__version__.split('+',1)[0]!=expected['torch']:
 raise RuntimeError(f'Qwen3.5-9B package view differs: expected={expected}, got={versions}, torch={torch.__version__}')
print('[Qwen3.5-9B RGB efficiency dependencies] '+repr(versions),flush=True)
entry=ROOT/'scripts/evaluate_qwen35_9b_rgb_efficiency.py';sys.argv=[str(entry),*sys.argv[1:]];runpy.run_path(str(entry),run_name='__main__')
