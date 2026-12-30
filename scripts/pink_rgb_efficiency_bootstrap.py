"""Run PINK efficiency with the accepted Python 3.10 package layering."""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.version_info[:2] != (3, 10):
    raise RuntimeError('PINK RGB efficiency requires the accepted Python 3.10 runtime')

sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
from pink_rgbt_dependencies import package_views

PACKAGES = package_views(ROOT)
sys.path[2:2] = [str(path) for path in PACKAGES]
print('[PINK RGB efficiency dependencies] ' + ','.join(map(str, PACKAGES)), flush=True)

sys.path.insert(4, str(ROOT / 'vendor/Pink-official'))
entry = ROOT / 'scripts/evaluate_pink_rgb_efficiency.py'
sys.argv = [str(entry), *sys.argv[1:]]
runpy.run_path(str(entry), run_name='__main__')
