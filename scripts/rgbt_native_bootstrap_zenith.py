#!/usr/bin/env python3
"""Read-only dependency selection matching the existing single-modal runtimes."""
import argparse
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]


def wedetect_dependencies():
    """Relocate only original WeDetect top-level links into an isolated view."""
    source = ROOT / '.venvs/wedetect/lib/python3.12/site-packages'
    view = ROOT / '.venvs/wedetect_rgbt_zenith/runtime'
    view.mkdir(parents=True, exist_ok=True)
    with (view.parent / '.relocation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for entry in source.iterdir():
            if entry.name == '__pycache__' or entry.suffix == '.pth':
                continue
            target = entry
            if entry.is_symlink():
                link = entry.readlink()
                target = entry.parent / link if not link.is_absolute() else link
                old_root = './'
                if str(target).startswith(old_root):
                    target = ROOT / str(target)[len(old_root):]
            if not target.exists():
                raise FileNotFoundError(f'Original WeDetect dependency unavailable: {entry} -> {target}')
            mapped = view / entry.name
            if mapped.is_symlink():
                if mapped.readlink() != target:
                    raise RuntimeError(f'Unexpected existing dependency mapping: {mapped}')
            elif mapped.exists():
                raise RuntimeError(f'Unexpected non-link dependency: {mapped}')
            else:
                mapped.symlink_to(target)
    return view


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile', choices=('wedetect', 'vlxseek'), required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--launch', action='store_true')
    parser.add_argument('--environment-only', action='store_true')
    args, forwarded = parser.parse_known_args()
    if not sys.flags.no_site:
        parser.error('invoke this bootstrap with Python -S to avoid unrelated site packages')
    if args.workers < 1:
        parser.error('--workers must be positive')
    if args.profile == 'vlxseek':
        dependencies = [ROOT / '.venvs/vlxseek_zenith/runtime',
                        ROOT / '.venvs/egm/lib/python3.12/site-packages']
        vendor = ROOT / 'vendor/VLXSeek_zenith'
        expected = {'torch': '2.8.0', 'transformers': '5.13.0', 'torchvision': '0.23.0'}
    else:
        # Original WeDetect env pins TF4.57.1/FA2/timm. Its .pth refers to the
        # old mount; select the same underlying Torch dependencies explicitly.
        dependencies = [wedetect_dependencies(),
                        ROOT / '.venvs/egm/lib/python3.12/site-packages']
        vendor = ROOT / 'vendor/WeDetect'
        expected = {'torch': '2.8.0', 'transformers': '4.57.1', 'torchvision': '0.23.0'}
    for path in dependencies:
        if not path.is_dir():
            raise FileNotFoundError(path)
    sys.path[:0] = list(map(str, [ROOT, ROOT / 'scripts', vendor, *dependencies]))
    import torch
    import transformers
    from packaging.version import Version
    versions = {name: importlib.metadata.version(name) for name in
                ('torch', 'torchvision', 'transformers', 'flash-attn', 'timm', 'numpy')}
    for name, required in expected.items():
        if Version(versions[name]).base_version != required:
            raise RuntimeError(f'{name} {versions[name]} differs from the single-modal runtime {required}')
    if Version(torch.__version__).base_version != Version(versions['torch']).base_version:
        raise RuntimeError('Loaded Torch and installed Torch metadata disagree')
    if not any((candidate := base / 'torch/__init__.py').is_file() and
               candidate.samefile(torch.__file__) for base in dependencies):
        raise RuntimeError(f'Torch loaded outside project dependencies: {torch.__file__}')
    if transformers.__version__ != versions['transformers']:
        raise RuntimeError('Loaded Transformers and metadata disagree')
    info = dict(profile=args.profile, project=str(ROOT), python=sys.executable,
                versions=versions, torch_file=torch.__file__, transformers_file=transformers.__file__)
    print('Native dependency check: ' + json.dumps(info), flush=True)
    if args.environment_only:
        return
    if args.launch:
        if torch.cuda.device_count() < args.workers:
            raise RuntimeError(f'Requested {args.workers} workers, only {torch.cuda.device_count()} visible GPUs')
        from torch.distributed.run import main as launch
        launch(['--standalone', '--nnodes=1', f'--nproc-per-node={args.workers}', '--no-python',
                sys.executable, '-u', '-S', str(Path(__file__).resolve()),
                '--profile', args.profile, *forwarded])
        return
    entry = ROOT / 'scripts' / f'evaluate_{args.profile}_rgbt.py'
    sys.argv = [str(entry), *forwarded]
    runpy.run_path(str(entry), run_name='__main__')


if __name__ == '__main__':
    main()
