"""Launch RGB-T with the same dependency order as aligned Qwen RGB and T."""
import fcntl
import hashlib
import json
import os
import re
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPENDENCY_ROOT = ROOT / '.venvs/qwen2vl_t_zenith'
ALIGNED_SOURCES = [DEPENDENCY_ROOT / 'karl_runtime', DEPENDENCY_ROOT / 'runtime']
EXPECTED_VERSIONS = {
    'torch': '2.8.0', 'torchvision': '0.23.0', 'transformers': '4.57.1',
    'Pillow': '12.3.0', 'numpy': '2.2.6', 'accelerate': '1.11.0',
}
MODELS = ('qwen2vl', 'qwen25vl', 'qwen3vl', 'qwen3vl_2b', 'qwen3vl_4b')


def dependency_view():
    """Expose each package and its metadata once, with aligned RGB/T precedence."""
    targets = {}
    distributions = set()
    for source in ALIGNED_SOURCES:
        if not source.is_dir():
            raise FileNotFoundError(f'Aligned Qwen dependency view missing: {source}')
        for entry in sorted(source.iterdir()):
            if entry.name in targets or entry.name == '__pycache__' or entry.suffix in {'.pth', '.pyc'}:
                continue
            if entry.name.endswith('.dist-info'):
                name, _ = entry.name.removesuffix('.dist-info').split('-', 1)
                name = re.sub(r'[-_.]+', '-', name).lower()
                if name in distributions:
                    continue
                distributions.add(name)
            # Track the package selected inside the checkout, even when
            # its unchanged files are mounted from an external asset tree.
            entry.resolve(strict=True)
            targets[entry.name] = entry

    layout = {name: str(path.relative_to(ROOT)) for name, path in targets.items()}
    digest = hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()[:20]
    owner = ROOT / '.venvs/qwen_rgbt_aligned'
    owner.mkdir(exist_ok=True)
    view = owner / digest / 'site-packages'
    with (owner / '.build.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        view.mkdir(parents=True, exist_ok=True)
        if {entry.name for entry in view.iterdir()} - targets.keys():
            raise RuntimeError(f'Unexpected packages in {view}')
        for name, target in targets.items():
            link = view / name
            relative_target = os.path.relpath(target, link.parent)
            if link.is_symlink():
                if os.readlink(link) != relative_target:
                    raise RuntimeError(f'Dependency link changed: {link}')
            else:
                link.symlink_to(relative_target, target_is_directory=target.is_dir())
    return view


def dependency_record(view):
    import accelerate

    versions = {name: metadata.version(name) for name in EXPECTED_VERSIONS}
    accelerate_path = Path(accelerate.__file__).resolve()
    expected_module = view / 'accelerate/__init__.py'
    metadata_dirs = list(view.glob('accelerate-*.dist-info'))
    if (versions != EXPECTED_VERSIONS or accelerate.__version__ != versions['accelerate']
            or accelerate_path != expected_module.resolve()
            or [p.name for p in metadata_dirs] != ['accelerate-1.11.0.dist-info']):
        raise RuntimeError(f'Unexpected Qwen dependencies: {versions}, '
                           f'accelerate import={accelerate.__version__} at {accelerate_path}')
    return {
        'runtime_versions': versions,
        'dependency_view': str(view.relative_to(ROOT)),
        'aligned_dependency_sources': [str(path.relative_to(ROOT)) for path in ALIGNED_SOURCES],
        'accelerate_import_version': accelerate.__version__,
        'accelerate_module': str(expected_module.relative_to(ROOT)),
        'accelerate_init_sha256': hashlib.sha256(accelerate_path.read_bytes()).hexdigest(),
        'accelerate_metadata_sha256': hashlib.sha256(
            (metadata_dirs[0] / 'METADATA').read_bytes()).hexdigest(),
    }


def main():
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError('Aligned Qwen evaluation requires Python 3.12')
    view = dependency_view()
    sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT), str(view)]
    mode, model_name, output, *arguments = sys.argv[1:]
    if model_name not in MODELS:
        raise ValueError(f'Unsupported Qwen RGB-T model: {model_name}')
    environment = dependency_record(view)
    if mode == 'launch':
        import torch
        from torch.distributed.run import main as torchrun

        workers = int(os.environ.get('QWEN_RGBT_GPUS', '8'))
        if os.environ.get('WORLD_SIZE', '1') != '1':
            raise RuntimeError('Start the Bash entry once per node. It launches torchrun.')
        if torch.cuda.device_count() < workers:
            raise RuntimeError(f'Requested {workers} GPUs, visible {torch.cuda.device_count()}')
        print(f'Qwen RGB-T {model_name}: {workers} GPU replicas, '
              f'accelerate={environment["accelerate_import_version"]}', flush=True)
        torchrun([
            '--standalone', '--nnodes=1', f'--nproc-per-node={workers}',
            '--log-dir', str(Path(output) / 'ddp_logs'), '--tee', '3',
            '--no-python', sys.executable, '-u', '-S', str(Path(__file__).resolve()),
            'worker', model_name, output, *arguments,
        ])
    elif mode in ('worker', 'check'):
        from qwen_rgbt_parallel import main as evaluate

        evaluate(model_name, Path(output), arguments, environment, check_only=mode == 'check')
    else:
        raise ValueError(f'Unexpected Qwen RGB-T launch mode: {mode}')


if __name__ == '__main__':
    main()
