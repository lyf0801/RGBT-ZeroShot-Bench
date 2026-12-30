"""Use the validated read-only RealVLG dependency providers."""
import runpy, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.version_info[:2] != (3, 12):
    raise RuntimeError('RealVLG RGB efficiency requires Python 3.12')
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
from realvlgr1_rgbt_dependencies import package_views
packages = package_views(ROOT)
sys.path[2:2] = [str(path) for path in packages]
import importlib.metadata, torch
versions = {name: importlib.metadata.version(name)
            for name in ('torch', 'transformers', 'qwen-vl-utils', 'accelerate')}
expected = {'torch': '2.8.0', 'transformers': '4.57.0', 'qwen-vl-utils': '0.0.14', 'accelerate': '1.11.0'}
if versions != expected or torch.__version__.split('+', 1)[0] != expected['torch']:
    raise RuntimeError(f'RealVLG package view differs: expected={expected}, got={versions}, torch={torch.__version__}')
print('[RealVLG RGB efficiency dependencies] ' + repr(versions), flush=True)
entry = ROOT / 'scripts/evaluate_realvlgr1_rgb_efficiency.py'
sys.argv = [str(entry), *sys.argv[1:]]
runpy.run_path(str(entry), run_name='__main__')
