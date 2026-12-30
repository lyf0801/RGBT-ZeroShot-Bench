"""Verify official UFO REC delta, frozen base, and the author's native code."""
import fcntl
import hashlib
import json
from pathlib import Path

REPO = 'kanashi6/UFO'
REVISION = '3e870af6e62e39e1ccfb3385ee91b83f8213074d'
SOURCE_REVISION = '6976de9b3b84d54b7ebdd38e99c422ecbc8ba1cc'
BASE_REPO = 'OpenGVLab/InternVL2_5-8B'
BASE_REVISION = 'e9e4c0dc1db56bfab10458671519b7fa3dd29463'
DELTA = 'ufo-internvl2_5-8b-rec.pth'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def verify(checkpoint, root):
    checkpoint, root = Path(checkpoint), Path(root)
    report = root / 'configs/references/ufo'
    source = root / 'vendor/UFO_zenith'
    spec = json.loads((source / 'source_manifest.json').read_text())
    if spec['revision'] != SOURCE_REVISION:
        raise ValueError('Wrong official UFO source revision')
    for name, expected in spec['files'].items():
        if sha256(source / name) != expected:
            raise ValueError(f'Official source changed: {name}')
    meta = json.loads((report / 'delta.json').read_text())
    base_meta = json.loads((report / 'base.json').read_text())
    if meta['sha'] != REVISION or base_meta['sha'] != BASE_REVISION:
        raise ValueError('Unexpected official checkpoint revision')
    delta = next(x for x in meta['siblings'] if x['rfilename'] == DELTA)
    base = {x['rfilename']: x for x in base_meta['siblings']}
    entries = [(checkpoint / DELTA, delta)]
    view = checkpoint / 'base'
    view_manifest = json.loads((view / 'view_manifest.json').read_text())
    for name in view_manifest['files']:
        if name == 'modeling_internvl_chat.py':
            if sha256(view / name) != spec['files'][name]:
                raise ValueError('Author-provided UFO base wrapper changed')
        else:
            entries.append((view / name, base[name]))
    lock = (checkpoint / '.verification.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX)
    stats = {}
    for path, entry in entries:
        st = path.stat()
        if st.st_size != entry['size']:
            raise ValueError(f'Official asset size mismatch: {path}')
        stats[str(path.relative_to(checkpoint))] = [st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino]
    fingerprint = dict(source_manifest=sha256(source / 'source_manifest.json'),
        delta_spec=sha256(report / 'delta.json'), base_spec=sha256(report / 'base.json'),
        view_manifest=sha256(view / 'view_manifest.json'))
    cache = checkpoint / 'official_assets_verified.json'
    if cache.exists():
        previous = json.loads(cache.read_text())
        if previous.get('file_stats') == stats and previous.get('specs') == fingerprint:
            return {k: v for k, v in previous.items() if k != 'file_stats'}
    hashes = {}
    for path, entry in entries:
        digest = sha256(path)
        if entry.get('lfs'):
            if digest != entry['lfs']['sha256']:
                raise ValueError(f'Official SHA256 mismatch: {path}')
        else:
            data = path.read_bytes()
            if hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest() != entry['blobId']:
                raise ValueError(f'Official Git blob mismatch: {path}')
        hashes[str(path.relative_to(checkpoint))] = digest
    result = dict(repo=REPO, revision=REVISION, variant='InternVL2.5-8B-REC-ft',
        source_revision=SOURCE_REVISION, base_repo=BASE_REPO, base_revision=BASE_REVISION,
        sha256=hashes, specs=fingerprint)
    temp = cache.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(result, file_stats=stats), indent=2) + '\n')
    temp.replace(cache)
    return result
