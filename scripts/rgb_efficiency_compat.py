"""Check native RGB histories against the audited release, without editing them."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pins():
    return json.loads((ROOT / 'configs/verification_files.json').read_bytes())


def verify_sources(recorded, *, prefix='', required=()):
    """Allow only the recorded file or a reviewed migration of that same path."""
    if not recorded or not set(required).issubset(recorded):
        raise ValueError('Missing required RGB source digests')
    pins = _pins()
    for name, expected in recorded.items():
        rel = Path(prefix) / name
        if not isinstance(expected, str):
            raise ValueError(f'Missing RGB source digest: {name}')
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError(f'Invalid RGB source path: {name}')
        current = _digest(ROOT / rel)
        pin = pins['files'].get(rel.as_posix())
        if pin is None:
            if current == expected:
                continue
        elif current == pin and expected in (pin, pins['archived'].get(rel.as_posix())):
            continue
        raise ValueError(f'RGB source mismatch: {rel}')


def verify_evaluator(model, recorded, files, *, prefix=''):
    """Check either a current file set or a known complete historical one."""
    pins = _pins()
    if set(recorded) != set(files):
        encoded = json.dumps(recorded, sort_keys=True, separators=(',', ':')).encode()
        if hashlib.sha256(encoded).hexdigest() not in pins['prior_evaluators'].get(model, []):
            raise ValueError(f'Unrecognized source set for {model}')
        # The historical keys no longer identify local files. Verify every
        # replacement against the current release before accepting the history.
        recorded = {name: pins['files'][(Path(prefix) / name).as_posix()] for name in files}
    verify_sources(recorded, prefix=prefix, required=files)


def lenna_bert_matches(receipt, expected):
    """Compare BERT identity and every file digest, allowing the two download layouts."""
    if receipt == expected:
        return True
    remote = f"https://huggingface.co/{expected['repo']}/resolve/{expected['revision']}/pytorch_model.bin"
    if receipt.get('weight_source') == remote:
        # setup_model.fetch downloads all five files from one pinned Hub revision.
        hub = dict(expected, weight_source=remote)
        hub.pop('config_tokenizer_source', None)
        return receipt == hub
    # The original receipt identifies the local copy by a machine-specific path.
    path = Path(receipt.get('weight_source', ''))
    return (path.is_absolute() and path.parts[-4:] == Path(expected['weight_source']).parts[-4:]
            and dict(receipt, weight_source=expected['weight_source']) == expected)


def load_rgb_protocol(history, reference, *, exact=False, fields=None):
    """Verify the input history, then return the release settings for local asset checks.

    The original digest is paired with this exact release reference. Never ignore
    a path or a source digest across arbitrary protocols. Fresh histories retain
    each evaluator's existing byte, full JSON or field comparison.
    """
    rel = reference.relative_to(ROOT).as_posix()
    pins = _pins()
    pin = pins['files'][rel]
    data = reference.read_bytes()
    if hashlib.sha256(data).hexdigest() != pin:
        raise ValueError(f'Changed release RGB reference: {rel}')
    accepted = json.loads(data)
    raw = (history / 'protocol.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() in (pin, pins['archived'].get(rel)):
        return accepted

    saved = json.loads(raw)
    if not isinstance(saved, dict):
        raise ValueError(f'Invalid RGB protocol for {reference.stem}')
    if reference.stem == 'lenna':
        # A fresh fetch records a Hub URL instead of the historical local copy.
        bert = saved.get('auxiliary_checkpoints', {}).get('bert', {})
        expected = accepted['auxiliary_checkpoints']['bert']
        if bert != expected and lenna_bert_matches(bert, expected):
            saved['auxiliary_checkpoints']['bert'] = expected
            if saved == accepted:
                return accepted
    keys = fields if fields is not None else set(saved) | set(accepted)
    changed = sorted(k for k in keys if k not in saved or k not in accepted or saved[k] != accepted[k])
    if changed or exact:
        detail = ', '.join(changed) or 'file encoding or formatting'
        raise ValueError(f'{reference.stem} RGB protocol mismatch: {detail}')
    return accepted

