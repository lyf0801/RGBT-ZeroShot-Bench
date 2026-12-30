"""Pinned IoU-PD assets, cached full verification under a process lock."""
import fcntl
import hashlib
import json
from pathlib import Path

REPO = 'xyzzzh/IoU-PD'
REVISION = 'ef4c846cb5b8caea60dedbd7da7f4a8b2d42653e'
WEIGHTS = {
    'model-00001-of-00002.safetensors': 'ac6fce863704e1cb944e81157ac5c0e8f32726860e8d4becab0044d79c001026',
    'model-00002-of-00002.safetensors': '64fc4aa5f4f89dd94517dad0c414d0706891dd45ef0ced92aeb2059e4bb03951',
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def verify(checkpoint, root):
    checkpoint = Path(checkpoint)
    source = Path(root) / 'configs/references/ioupd/official_repository_files.json'
    spec = json.loads(source.read_text())
    if spec['repo'] != REPO or spec['revision'] != REVISION:
        raise ValueError('Unexpected IoU-PD repository or revision')
    files = [f for f in spec['files'] if f['rfilename'] != '.gitattributes']
    if {f['rfilename']: f['lfs']['sha256'] for f in files if f['rfilename'] in WEIGHTS} != WEIGHTS:
        raise ValueError('Official IoU-PD weight hashes differ from pinned values')
    cache_root=Path(root)/'runs/task_tmp/ioupd_t_integrity';cache_root.mkdir(parents=True,exist_ok=True)
    lock = (cache_root / '.verification.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX)
    stats = {}
    for entry in files:
        p = checkpoint / entry['rfilename']
        stat = p.stat()
        if stat.st_size != entry['size']:
            raise ValueError(f'IoU-PD asset size mismatch: {p.name}')
        stats[p.name] = [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino]
    cache = cache_root / 'integrity_verified.json'
    if cache.exists():
        old = json.loads(cache.read_text())
        if old.get('official_spec_sha256') == sha256(source) and old.get('file_stats') == stats:
            return {k: v for k, v in old.items() if k != 'file_stats'}
    hashes = {}
    for entry in files:
        p = checkpoint / entry['rfilename']
        hashes[p.name] = sha256(p)
        if entry.get('lfs'):
            if hashes[p.name] != entry['lfs']['sha256']:
                raise ValueError(f'Official IoU-PD SHA256 mismatch: {p.name}')
        else:
            data = p.read_bytes()
            if hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest() != entry['blobId']:
                raise ValueError(f'Official IoU-PD Git blob mismatch: {p.name}')
    result = dict(repo=REPO, revision=REVISION, sha256=hashes, official_spec_sha256=sha256(source))
    tmp = cache.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(result, file_stats=stats), indent=2) + '\n')
    tmp.replace(cache)
    return result
