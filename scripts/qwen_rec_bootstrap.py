#!/usr/bin/env python3
"""Read-only relocated dependency view for the isolated Qwen3-VL REC entry."""
from pathlib import Path
import runpy
import sys
root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / 'scripts'), str(root)]
family = 'qwen3vl'
for index, argument in enumerate(sys.argv[1:], 1):
    if argument == '--family' and index + 1 < len(sys.argv):
        family = sys.argv[index + 1]
    elif argument.startswith('--family='):
        family = argument.split('=', 1)[1]
if family in ('qwen35','qwen38'):
    from qwen35_rec_adapter import dependency_paths
    sys.path[:0] = [str(p) for p in dependency_paths(root)]
else:
    for relative in ('.venvs/qwen2vl_t_zenith/runtime', '.venvs/qwen2vl_t_zenith/karl_runtime'):
        folder = root / relative
        if not folder.is_dir():
            raise FileNotFoundError('Existing relocated dependency view missing: ' + str(folder))
        sys.path.insert(0, str(folder))
sys.path[:0] = [str(root / 'scripts'), str(root)]
sys.argv[0] = str(root / 'scripts/evaluate_qwen.py')
runpy.run_path(sys.argv[0], run_name='__main__')
