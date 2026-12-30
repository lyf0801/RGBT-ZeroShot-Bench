"""Run NExT-Chat RGB efficiency using its original Python 3.10 package view."""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.version_info[:2] != (3, 10):
    raise RuntimeError('NExT-Chat efficiency requires the original Python 3.10 runtime')
BASE = ROOT.parents[1] / 'miniconda3/envs/pytorch2.3.1'
packages = [ROOT / '.venvs/nextchat_t_zenith/lib/python3.10/site-packages',
            BASE / 'lib/python3.10/site-packages']
if any(not path.is_dir() for path in packages):
    raise FileNotFoundError(f'Missing original NExT-Chat package paths: {packages}')
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT), str(ROOT / 'vendor/NextChat'),
                *map(str, packages)]
entry = ROOT / 'scripts/evaluate_nextchat_rgb_efficiency.py'
sys.argv = [str(entry), *sys.argv[1:]]
runpy.run_path(str(entry), run_name='__main__')
