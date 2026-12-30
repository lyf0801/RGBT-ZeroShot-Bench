"""Launch MiniCPM RGB efficiency from its exact relocatable single-modal runtime."""
import fcntl
import hashlib
import json
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.version_info[:2] != (3, 12):
    raise RuntimeError('MiniCPM-V-4.5 RGB efficiency requires Python 3.12')

sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
from minicpm_migician_rgbt_dependencies import resolve_package

SITE = ROOT / '.venvs/minicpm45/lib/python3.12/site-packages'
RUNTIME_FILE = SITE / 'shared_runtime.pth'
HOME = ROOT.parents[1]
sources = []
for raw in RUNTIME_FILE.read_text(encoding='utf-8').splitlines():
    raw = raw.strip()
    if raw and not raw.startswith('#'):
        source = resolve_package(Path(raw), HOME)
        if not source.is_dir():
            raise FileNotFoundError(source)
        sources.append(source)
if len(sources) != 2:
    raise RuntimeError(f'Expected the original two-path MiniCPM runtime, got {sources}')

layout = {'model_site': str(SITE.relative_to(ROOT)),
          'shared_runtime': [str(path.relative_to(ROOT)) for path in sources]}
key = hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()[:20]
owner = ROOT / '.venvs/minicpm45_rgb_efficiency_runtime'
view = owner / key
owner.mkdir(parents=True, exist_ok=True)
with (owner / '.build.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    view.mkdir(exist_ok=True)
    paths = [SITE]
    for index, source in enumerate(sources):
        target_dir = view / str(index)
        target_dir.mkdir(exist_ok=True)
        for entry in sorted(source.iterdir()):
            if entry.name == '__pycache__' or entry.name.endswith(('.pyc', '.pth')):
                continue
            resolved = resolve_package(entry, HOME)
            target = target_dir / entry.name
            relative = os.path.relpath(resolved, target_dir)
            if target.is_symlink():
                if os.readlink(target) != relative:
                    raise RuntimeError(f'Unexpected runtime view entry: {target}')
            elif target.exists():
                raise RuntimeError(f'Unexpected runtime view contents: {target}')
            else:
                target.symlink_to(relative, target_is_directory=resolved.is_dir())
        paths.append(target_dir)
    manifest = view / 'runtime_layout.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != layout:
        raise RuntimeError('MiniCPM runtime view identity changed')
    if not manifest.exists():
        manifest.write_text(json.dumps(layout, indent=2) + '\n', encoding='utf-8')

sys.path[:0] = [str(path) for path in paths]
entry = ROOT / 'scripts/evaluate_minicpm45_rgb_efficiency.py'
sys.argv = [str(entry), *sys.argv[1:]]
print(f'[MiniCPM RGB runtime] {paths}', flush=True)
runpy.run_path(str(entry), run_name='__main__')
