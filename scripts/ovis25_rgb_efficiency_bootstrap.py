"""Run Ovis2.5 RGB efficiency with the existing read-only dependency views."""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.version_info[:2] != (3, 12):
    raise RuntimeError('Ovis2.5 efficiency requires Python 3.12')
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
from ovis25_rgbt_dependencies import package_views

packages = package_views(ROOT)
sys.path[2:2] = [str(path) for path in packages]
print('[Ovis2.5 RGB efficiency dependencies] ' + ','.join(map(str, packages)), flush=True)
entry = ROOT / 'scripts/evaluate_ovis25_rgb_efficiency.py'
sys.argv = [str(entry), *sys.argv[1:]]
runpy.run_path(str(entry), run_name='__main__')
