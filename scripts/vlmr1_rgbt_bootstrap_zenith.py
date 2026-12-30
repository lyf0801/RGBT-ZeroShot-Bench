"""Relocate the unchanged VLM-R1 single-modal dependency versions on this mount."""
import importlib.metadata
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = [ROOT / '.venvs/vlmr1_rgbt_zenith/runtime',
            ROOT / '.venvs/karl_t_zenith/lib/python3.12/site-packages',
            ROOT / '.venvs/egm/lib/python3.12/site-packages']
if any(not path.is_dir() for path in PACKAGES):
    raise FileNotFoundError(PACKAGES)
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), *map(str, PACKAGES)]
EXPECTED = {'torch': '2.8.0', 'transformers': '4.57.1',
            'qwen-vl-utils': '0.0.14', 'accelerate': '1.11.0'}
for package, expected in EXPECTED.items():
    actual = importlib.metadata.version(package).split('+')[0]
    if actual != expected:
        raise RuntimeError(f'Single-modal dependency mismatch: {package}={actual}; expected {expected}')

if len(sys.argv) > 1 and sys.argv[1] == '--launch':
    import argparse
    import torch
    from torch.distributed.run import main

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--launch', action='store_true')
    parser.add_argument('--workers', type=int, default=8)
    args, remaining = parser.parse_known_args()
    if args.workers < 1 or args.workers > torch.cuda.device_count():
        parser.error(f'{args.workers} workers requested; {torch.cuda.device_count()} visible CUDA devices')
    if int(os.environ.get('WORLD_SIZE', '1')) > 1:
        parser.error('Launch once on one node; do not wrap this script with another torchrun')
    print(f'VLM-R1 dependencies verified: {EXPECTED}; visible GPUs={torch.cuda.device_count()}', flush=True)
    main(['--standalone', '--nnodes=1', f'--nproc-per-node={args.workers}',
          '--no-python', sys.executable, '-u', '-S', str(Path(__file__).resolve()),
          *remaining])
else:
    entry = ROOT / 'scripts/evaluate_vlmr1_rgbt_ddp.py'
    sys.argv = [str(entry), *sys.argv[1:]]
    runpy.run_path(str(entry), run_name='__main__')
