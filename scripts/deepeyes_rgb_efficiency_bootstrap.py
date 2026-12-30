"""Reuse exactly the retained DeepEyes RGB bootstrap dependency order."""
import importlib.metadata
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
paths = [ROOT/'.venvs/deepeyes_zenith/runtime',
         ROOT/'.venvs/regionreasoner_zenith/runtime',
         ROOT/'.venvs/egm/lib/python3.12/site-packages']
for path in paths:
    if not path.is_dir():
        raise FileNotFoundError(path)
sys.path[:0] = [str(ROOT), str(ROOT/'scripts'), *(str(p) for p in paths)]
for name in ('torch', 'transformers', 'flash_attn', 'accelerate', 'numpy', 'Pillow'):
    distribution = importlib.metadata.distribution(name)
    if not distribution.version:
        raise RuntimeError(f'Missing native {name} version in {distribution._path}')
    print(f'[DeepEyes accepted dependency] {name}={distribution.version} '
          f'metadata={distribution._path}', flush=True)
entry = ROOT/'scripts/evaluate_deepeyes_rgb_efficiency.py'
sys.argv = [str(entry), *sys.argv[1:]]
runpy.run_path(str(entry), run_name='__main__')
