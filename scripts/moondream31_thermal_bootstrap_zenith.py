"""Isolated official Photon wheels, read-only shared Torch dependencies."""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'),
               str(ROOT / '.venvs/moondream31_zenith/runtime'),
               str(ROOT / '.venvs/egm/lib/python3.12/site-packages')]
mode, *args = sys.argv[1:]
if mode == 'env':
    import importlib.metadata
    import moondream
    print({k: importlib.metadata.version(k) for k in
          ('torch', 'moondream', 'kestrel', 'kestrel-native', 'kestrel-kernels', 'Pillow')}, flush=True)
    assert 'moondream3.1-9B-A2B' in moondream.photon_models()
    print('Official Photon model registration passed', flush=True)
elif mode == 'worker':
    script = ROOT / 'scripts/evaluate_moondream31_thermal_zenith.py'
    sys.argv = [str(script), *args]
    runpy.run_path(str(script), run_name='__main__')
else:
    raise ValueError('Mode must be env or worker')
