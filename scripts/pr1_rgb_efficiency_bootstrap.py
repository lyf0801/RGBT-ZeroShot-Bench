"""Run PR1 RGB efficiency with the original RGB-only dependency order."""
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.version_info[:2] != (3, 12):
    raise RuntimeError('PR1 RGB efficiency requires Python 3.12')

sys.path[:0] = [str(ROOT / 'scripts/pr1_runtime_shims'), str(ROOT / 'scripts'), str(ROOT)]
from pr1_rgbt_dependencies import package_views

all_views = package_views(ROOT)
# The RGB evaluator used pr1's site packages followed by the egm runtime.pth
# provider. The thermal-only view is deliberately excluded.
packages = all_views[1:]
if len(packages) != 2:
    raise RuntimeError(f'Expected the original PR1 RGB and egm package providers: {packages}')
sys.path[3:3] = list(map(str, packages))
os.environ['PYTHONPATH'] = os.pathsep.join([
    str(ROOT / 'scripts/pr1_runtime_shims'), str(ROOT / 'scripts'), str(ROOT),
    *map(str, packages)])
print('[PR1 RGB efficiency dependencies] ' + ','.join(map(str, packages)), flush=True)

entry = ROOT / 'scripts/evaluate_pr1_rgb_efficiency.py'
sys.argv = [str(entry), *sys.argv[1:]]
runpy.run_path(str(entry), run_name='__main__')
