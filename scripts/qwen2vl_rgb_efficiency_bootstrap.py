"""Use the original Qwen2-VL relocated dependency views in their REC order."""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.version_info[:2] != (3, 12):
    raise RuntimeError('Qwen2-VL RGB efficiency requires Python 3.12')

sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
for relative in ('.venvs/qwen2vl_t_zenith/runtime', '.venvs/qwen2vl_t_zenith/karl_runtime'):
    provider = ROOT / relative
    if not provider.is_dir():
        raise FileNotFoundError('Accepted Qwen2-VL package view missing: ' + str(provider))
    sys.path.insert(0, str(provider))
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]

import importlib.metadata
import torch
import transformers

versions = {name: importlib.metadata.version(name)
            for name in ('torch', 'transformers', 'accelerate', 'Pillow')}
expected = {'torch': '2.8.0', 'transformers': '4.57.1', 'accelerate': '1.11.0', 'Pillow': '12.3.0'}
if versions != expected or torch.__version__.split('+', 1)[0] != expected['torch']:
    raise RuntimeError(f'Qwen2-VL package view differs: expected={expected}, got={versions}, '
                       f'torch={torch.__version__}')
print('[Qwen2-VL RGB efficiency dependencies] ' + repr(versions), flush=True)

entry = ROOT / 'scripts/evaluate_qwen2vl_rgb_efficiency.py'
sys.argv = [str(entry), *sys.argv[1:]]
runpy.run_path(str(entry), run_name='__main__')
