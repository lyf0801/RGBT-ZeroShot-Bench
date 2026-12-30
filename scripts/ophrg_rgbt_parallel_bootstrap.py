"""Launch replicas using precisely the existing OP-HRG RGB-T dependencies."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
from ophrg_rgbt_dependencies import package_views
sys.path[2:2] = list(map(str, package_views(ROOT)))
if sys.version_info[:2] != (3, 12) or not sys.flags.no_site:
    raise RuntimeError('Original Python 3.12 -S required')
EXPECTED = {'torch': '2.8.0', 'torchvision': '0.23.0', 'transformers': '4.57.1',
            'Pillow': '12.3.0', 'numpy': '2.2.6', 'accelerate': '1.10.1',
            'safetensors': '0.8.0', 'flash-attn': '2.8.3'}
for name, expected in EXPECTED.items():
    actual = importlib.metadata.version(name).split('+')[0]
    if actual != expected:
        raise RuntimeError(f'Original dependency differs: {name}={actual}, expected {expected}')

if len(sys.argv) > 1 and sys.argv[1] == '--launch':
    import torch
    from torch.distributed.run import main
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--launch', action='store_true')
    parser.add_argument('--workers', type=int, default=8)
    args, forwarded = parser.parse_known_args()
    if not 1 <= args.workers <= torch.cuda.device_count():
        parser.error(f'{args.workers} workers requested; {torch.cuda.device_count()} GPUs visible')
    if int(os.environ.get('WORLD_SIZE', '1')) > 1:
        parser.error('Run this script once on one node; do not wrap another torchrun')
    print(f'OP-HRG original dependencies verified; launching {args.workers} ranks', flush=True)
    main(['--standalone', '--nnodes=1', f'--nproc-per-node={args.workers}', '--no-python',
          sys.executable, '-u', '-S', str(Path(__file__).resolve()), *forwarded])
else:
    entry = ROOT / 'scripts/evaluate_ophrg_rgbt.py'
    sys.argv = [str(entry), *sys.argv[1:]]
    runpy.run_path(str(entry), run_name='__main__')
