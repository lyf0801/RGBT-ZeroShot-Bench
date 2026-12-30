"""Verify pinned official checkpoint and unmodified inference source files."""
import fcntl
import hashlib
import json
from pathlib import Path

REPO = 'tencent/WeVisOne-VL-4B'
REVISION = '6b44a45873b4bbc7dca383922504430dc60eca23'
SOURCE_REVISION = '9a6bcd85404505df0d05cfb5d97512ccacf35dee'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def verify(checkpoint, root):
    checkpoint, root = Path(checkpoint), Path(root)
    spec_path = root / 'configs/references/wevisone/weights.json'
    spec = json.loads(spec_path.read_text())
    if spec['id'] != REPO or spec['sha'] != REVISION:
        raise ValueError('Unexpected WeVisOne official model revision')
    source_root = root / 'vendor/WeVisOneVL_zenith'
    source_spec_path = source_root / 'source_manifest.json'
    source_spec = json.loads(source_spec_path.read_text())
    if source_spec['revision'] != SOURCE_REVISION:
        raise ValueError('Unexpected WeVisOne source revision')
    for name, entry in source_spec['files'].items():
        if sha256(source_root / name) != entry['sha256']:
            raise ValueError(f'Official WeVisOne source changed: {name}')
    files = [entry for entry in spec['siblings'] if entry['rfilename'] != '.gitattributes']
    lock = (checkpoint / '.verification.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX)
    stats = {}
    for entry in files:
        path = checkpoint / entry['rfilename']
        stat = path.stat()
        if stat.st_size != entry['size']:
            raise ValueError(f'Official WeVisOne asset size mismatch: {path.name}')
        stats[path.name] = [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino]
    cache = checkpoint / 'official_assets_verified.json'
    spec_hash = sha256(spec_path)
    if cache.exists():
        previous = json.loads(cache.read_text())
        if previous.get('official_spec_sha256') == spec_hash and previous.get('file_stats') == stats:
            return {k: v for k, v in previous.items() if k != 'file_stats'}
    hashes = {}
    for entry in files:
        path = checkpoint / entry['rfilename']
        hashes[path.name] = sha256(path)
        if entry.get('lfs'):
            if hashes[path.name] != entry['lfs']['sha256']:
                raise ValueError(f'Official WeVisOne SHA256 mismatch: {path.name}')
        else:
            data = path.read_bytes()
            if hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest() != entry['blobId']:
                raise ValueError(f'Official WeVisOne Git blob mismatch: {path.name}')
    result = dict(repo=REPO, revision=REVISION, sha256=hashes,
                  official_spec_sha256=spec_hash, source_revision=SOURCE_REVISION,
                  source_spec_sha256=sha256(source_spec_path))
    temp = cache.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(result, file_stats=stats), indent=2) + '\n')
    temp.replace(cache)
    return result
