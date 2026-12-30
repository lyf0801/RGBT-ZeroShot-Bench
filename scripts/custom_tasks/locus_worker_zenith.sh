#!/usr/bin/env bash
BENCH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
set -Eeuo pipefail
ROOT="${PROJECT_ROOT:?PROJECT_ROOT must be set}"
ZENITH_HOME="${ZENITH_HOME:?ZENITH_HOME must be set}"
PYTHON_BASE="${ZENITH_PYTHON_BASE:?ZENITH_PYTHON_BASE must be set}"
exec "$PYTHON_BASE/bin/python3.12" -u -S - "$@" <<'PY'
import os, runpy, sys
from pathlib import Path
root = Path(os.environ['PROJECT_ROOT'])
extra = [root/'.venvs/locus_zenith/runtime', root/'.venvs/glm46v_zenith/runtime', root/'.venvs/egm/lib/python3.12/site-packages']
for path in extra:
    if not path.is_dir():
        raise FileNotFoundError(f'Missing LOCUS runtime dependency path: {path}')
sys.path[:0] = [str(root), str(root/'scripts'), *(str(path) for path in extra)]
if len(sys.argv) > 1 and sys.argv[1] == '--torchrun-launch':
    sys.argv = ['torchrun', *sys.argv[2:]]
    runpy.run_module('torch.distributed.run', run_name='__main__')
    sys.exit(0)
if '--data-root' in sys.argv:
    data_index = sys.argv.index('--data-root') + 1
    source = Path(sys.argv[data_index])/'rgbtvg/rgbtvg-images/all/rgb'
    view = Path(os.environ['TMPDIR'])/('locus_image_data_' + os.environ.get('RANK', 'standalone'))
    view_rgb = view/'rgbtvg/rgbtvg-images/all/rgb'
    view_rgb.mkdir(parents=True, exist_ok=True)
    for entry in source.iterdir():
        target = entry
        if entry.is_symlink() and not entry.is_file():
            raw = os.readlink(entry)
            if raw.startswith('${HOME}/'):
                target = Path(os.environ['ZENITH_HOME'])/raw[len('${HOME}/'):]
        if not target.is_file():
            raise FileNotFoundError(f'Cannot resolve image: {entry} -> {target}')
        link = view_rgb/entry.name
        if not link.is_symlink():
            link.symlink_to(target)
    sys.argv[data_index] = str(view)
sys.argv[0] = str(root/'scripts/evaluate_locus_zenith.py')
runpy.run_path(sys.argv[0], run_name='__main__')
PY
