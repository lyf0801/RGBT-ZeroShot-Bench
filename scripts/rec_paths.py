"""Output paths for single-image RGB and thermal evaluation."""
import os
from pathlib import Path
import re


def output_path(root, model, modality, requested, limit, parser):
    channel = modality.lower()
    if channel not in ('rgb', 't'):
        parser.error('Expected RGB or T')
    runs = root / 'runs'
    base = runs / f'custom_official_{channel}' / model
    target = requested or os.environ.get('TASK_OUTPUT')
    if not target:
        tag = os.environ.get('TASK_RUN_ID') or 'full'
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', tag):
            parser.error('Invalid TASK_RUN_ID')
        target = base / tag
    out = Path(target).absolute()
    smoke = runs / 'smoke' / model
    if out.parent not in (base, smoke) or out.resolve() != out or out.name in ('.', '..'):
        parser.error(f'Use a run directory inside {base} or {smoke}')
    if out.name in ('full', 'full_aligned') and (limit is not None or out.parent != base):
        parser.error('Use a separate diagnostic directory for limited runs')
    return out
