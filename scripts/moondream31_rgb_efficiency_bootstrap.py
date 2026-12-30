"""Launch Moondream RGB efficiency with the pinned official Photon runtime."""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.version_info[:2] != (3, 12):
    raise RuntimeError('Moondream3.1 efficiency requires Python 3.12')
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'),
                str(ROOT / '.venvs/moondream31_zenith/runtime'),
                str(ROOT / '.venvs/egm/lib/python3.12/site-packages')]

import importlib.metadata
import moondream

print('[Moondream RGB efficiency runtime]',
      {name: importlib.metadata.version(name) for name in
       ('torch', 'moondream', 'kestrel', 'kestrel-native', 'kestrel-kernels', 'tokenizers', 'Pillow')},
      flush=True)
if 'moondream3.1-9B-A2B' not in moondream.photon_models():
    raise RuntimeError('Official Photon Moondream3.1 model registration is unavailable')

entry = ROOT / 'scripts/evaluate_moondream31_rgb_efficiency.py'
sys.argv = [str(entry), *sys.argv[1:]]
runpy.run_path(str(entry), run_name='__main__')
