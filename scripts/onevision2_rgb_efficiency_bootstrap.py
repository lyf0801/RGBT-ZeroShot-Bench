"""Launch OneVision-2 RGB efficiency with the same dependency view as RGB eval."""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.version_info[:2] != (3, 12):
    raise RuntimeError('OneVision-2 efficiency requires the accepted Python 3.12 runtime')

PATHS = [ROOT / '.venvs/glm46v_zenith/runtime',
         ROOT / '.venvs/regionreasoner_zenith/runtime',
         ROOT / '.venvs/egm/lib/python3.12/site-packages']
if any(not path.is_dir() for path in PATHS):
    raise FileNotFoundError(f'Missing accepted OneVision-2 dependency path: {PATHS}')

sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), *(str(path) for path in PATHS)]
entry = ROOT / 'scripts/evaluate_onevision2_rgb_efficiency.py'
sys.argv = [str(entry), *sys.argv[1:]]
runpy.run_path(str(entry), run_name='__main__')
