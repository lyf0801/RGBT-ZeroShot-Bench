#!/usr/bin/env python3
"""Load the accepted Artemis dependencies before its RGB efficiency driver."""
import os
import importlib.metadata
import runpy
import sys
from pathlib import Path

root = Path(os.environ['ZENITH_PROJECT_ROOT']).resolve()
paths = [root/'vendor/Artemis_zenith/qwen_vl_utils',
         root/'.venvs/artemis_zenith/runtime',
         root/'.venvs/egm/lib/python3.12/site-packages']
for path in paths:
    if not path.is_dir():
        raise FileNotFoundError(f'Missing accepted Artemis dependency directory: {path}')
sys.path[:0] = [str(root), str(root/'scripts')] + [str(path) for path in paths]
# Fail before loading weights if the unchanged accepted environment is broken.
# Do not fabricate metadata versions or disable its native FlashAttention path.
for name in ('torch', 'transformers', 'flash_attn', 'numpy', 'accelerate'):
    distribution = importlib.metadata.distribution(name)
    if not distribution.version:
        raise RuntimeError(f'Missing {name} version in {distribution._path}')
    print(f'[Artemis accepted dependency] {name}={distribution.version} '
          f'metadata={distribution._path}', flush=True)
entry = root/'scripts/evaluate_artemis_rgb_efficiency.py'
sys.argv = [str(entry), *sys.argv[1:]]
runpy.run_path(str(entry), run_name='__main__')
