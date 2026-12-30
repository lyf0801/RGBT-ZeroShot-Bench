"""Run OP-HRG RGB efficiency with the exact existing worker dependency paths."""
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.version_info[:2] != (3, 12):
    raise RuntimeError('OP-HRG RGB efficiency requires the accepted Python 3.12 runtime')

EXTRA = [ROOT / '.venvs/ophrg_zenith/site-packages',
         ROOT / '.venvs/egm/lib/python3.12/site-packages']
if any(not path.is_dir() for path in EXTRA):
    raise FileNotFoundError(f'Missing accepted OP-HRG dependency path: {EXTRA}')
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), *(str(path) for path in EXTRA)]

from groundbench_paths import rgb_image_root

source = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG/image_data'
with rgb_image_root(source) as view:
    os.environ['OPHRG_EFFICIENCY_DATA_ROOT'] = str(view)
    entry = ROOT / 'scripts/evaluate_ophrg_rgb_efficiency.py'
    sys.argv = [str(entry), *sys.argv[1:]]
    runpy.run_path(str(entry), run_name='__main__')
