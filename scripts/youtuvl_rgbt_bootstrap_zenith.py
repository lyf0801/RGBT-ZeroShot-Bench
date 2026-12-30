"""Use the identical relocated dependencies as the Youtu-VL RGB/T entrypoints."""
import importlib.metadata
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
PATHS = [ROOT/'.venvs/youtuvl_zenith/runtime',
         ROOT/'.venvs/regionreasoner_zenith/runtime',
         ROOT/'.venvs/egm/lib/python3.12/site-packages']
if any(not p.is_dir() for p in PATHS):
    raise FileNotFoundError(PATHS)
sys.path[:0] = [str(ROOT), str(ROOT/'scripts'), *map(str, PATHS)]
EXPECTED = {'torch': '2.8.0', 'torchvision': '0.23.0', 'transformers': '4.57.1',
            'accelerate': '1.10.1', 'safetensors': '0.8.0', 'Pillow': '12.3.0',
            'flash-attn': '2.8.3.post2'}
for package, expected in EXPECTED.items():
    actual = importlib.metadata.version(package).split('+')[0]
    if actual != expected:
        raise RuntimeError(f'Youtu-VL single-modal dependency mismatch: {package}={actual}, expected {expected}')
if len(sys.argv) > 1 and sys.argv[1] == '--launch':
    import argparse
    import torch
    from torch.distributed.run import main
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--launch', action='store_true')
    parser.add_argument('--workers', type=int, default=8)
    args, remaining = parser.parse_known_args()
    if args.workers < 1 or args.workers > torch.cuda.device_count():
        parser.error(f'{args.workers} workers requested; {torch.cuda.device_count()} visible GPUs')
    if int(os.environ.get('WORLD_SIZE', '1')) > 1:
        parser.error('Launch this entry once on one node; do not wrap another torchrun')
    print(f'Youtu-VL single-modal dependencies verified: {EXPECTED}', flush=True)
    main(['--standalone', '--nnodes=1', f'--nproc-per-node={args.workers}', '--no-python',
          sys.executable, '-u', '-S', str(Path(__file__).resolve()), *remaining])
else:
    entry = ROOT/'scripts/evaluate_youtuvl_rgbt.py'
    sys.argv = [str(entry), *sys.argv[1:]]
    runpy.run_path(str(entry), run_name='__main__')
