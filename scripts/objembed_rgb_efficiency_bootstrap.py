"""Build a read-only ObjEmbed RGB efficiency view with accepted package metadata."""
import fcntl
import hashlib
import json
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.version_info[:2] != (3, 12):
    raise RuntimeError('ObjEmbed RGB efficiency requires Python 3.12')

sources = [ROOT / '.venvs/objembed_t_zenith/runtime',
           ROOT / '.venvs/egm/lib/python3.12/site-packages']
if any(not source.is_dir() for source in sources):
    raise FileNotFoundError(f'Missing existing ObjEmbed dependency sources: {sources}')

entries = {}
# The task runtime owns model-facing packages; EGM only supplies dependencies
# missing from that view. Resolve all links against this machine's mount paths.
for source in reversed(sources):
    for entry in sorted(source.iterdir()):
        if entry.name == '__pycache__' or entry.name.endswith(('.pyc', '.pth')):
            continue
        if entry.name in ('accelerate-1.10.1.dist-info', 'timm-1.0.16.dist-info'):
            continue
        if entry.name == 'accelerate-1.10.0.dist-info':
            continue
        resolved = entry.resolve(strict=True)
        entries[entry.name] = resolved

accepted_accelerate = sources[0] / 'accelerate-1.10.0.dist-info'
if not accepted_accelerate.exists():
    raise FileNotFoundError(accepted_accelerate)
entries['accelerate-1.10.0.dist-info'] = accepted_accelerate.resolve(strict=True)

layout = {name: os.path.relpath(target, ROOT) for name, target in sorted(entries.items())}
key = hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()[:20]
owner = ROOT / '.venvs/objembed_rgb_efficiency_runtime'
view = owner / key
owner.mkdir(parents=True, exist_ok=True)
with (owner / '.build.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    view.mkdir(exist_ok=True)
    for name, target in entries.items():
        link = view / name
        relative = os.path.relpath(target, view)
        if link.is_symlink():
            if os.readlink(link) != relative:
                raise RuntimeError(f'Unexpected ObjEmbed runtime view entry: {link}')
        elif link.exists():
            raise RuntimeError(f'Unexpected ObjEmbed runtime view contents: {link}')
        else:
            link.symlink_to(relative, target_is_directory=target.is_dir())
    manifest = view / 'runtime_layout.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != layout:
        raise RuntimeError('ObjEmbed RGB efficiency runtime view identity changed')
    if not manifest.exists():
        manifest.write_text(json.dumps(layout, indent=2) + '\n', encoding='utf-8')

sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT), str(ROOT / 'vendor/ObjEmbed'), str(view)]
import importlib.metadata

versions = {name: importlib.metadata.version(name) for name in
            ('torch', 'torchvision', 'transformers', 'timm', 'accelerate')}
print(f'[ObjEmbed RGB efficiency runtime] {versions}; view={view}', flush=True)
expected = {'torch': '2.8.0', 'torchvision': '0.23.0', 'transformers': '4.57.1',
            'timm': '1.0.22', 'accelerate': '1.10.0'}
if versions != expected:
    raise RuntimeError(f'ObjEmbed efficiency runtime mismatch: expected {expected}, got {versions}')

entry = ROOT / 'scripts/evaluate_objembed_rgb_efficiency.py'
sys.argv = [str(entry), *sys.argv[1:]]
runpy.run_path(str(entry), run_name='__main__')
