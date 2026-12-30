"""Complete nonquantized official Gemma 4 assets, pinned to HF Git commits."""
import fcntl
import hashlib
import json
from pathlib import Path

SPECS = {
    'gemma4_e4b': dict(repo='google/gemma-4-E4B-it',
        revision='4ecc2ba63bcac23ba4a767fc87025b1450f84c9c', directory='gemma-4-E4B-it'),
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def verify_single_image_sources(root, recorded):
    """Check the runtime and bootstrap used by a previous RGB or thermal run."""
    code = root / 'scripts'
    if sha256(code / 'gemma4_runtime_zenith.py') != recorded['gemma4_runtime_zenith.py']:
        raise ValueError('Gemma 4 single-image runtime mismatch')
    name = 'gemma4_bootstrap_zenith.py'
    current = sha256(code / name)
    if current == recorded[name]:
        return
    # These two launchers differ only in the optional validation commands.
    previous = '7cf9dc19f50cd488e5403ace1eda0b0f4e023d86c49017cd4df374488bc77a86'
    released = '48ecec099bdc930766349218d99b8d0fd829e1b03204630b6299430c2b4752f0'
    if recorded[name] != previous or current != released:
        raise ValueError('Gemma 4 single-image bootstrap mismatch')


def verify(key, checkpoint, root):
    checkpoint = Path(checkpoint)
    source = Path(root) / f'configs/references/{key}/official_repository_files.json'
    official = json.loads(source.read_text())
    spec = SPECS[key]
    if any(official[k] != spec[k] for k in ('repo', 'revision')):
        raise ValueError('Official repository/revision changed')
    suffixes = ('.safetensors', '.json', '.py', '.txt', '.model', '.bin', '.pth', '.jinja')
    files = [f for f in official['files'] if '/' not in f['rfilename']
             and f['rfilename'].endswith(suffixes) and f['rfilename'] != 'training_args.bin']
    if [f['rfilename'] for f in files if f['rfilename'].endswith('.safetensors')] != ['model.safetensors']:
        raise ValueError('Expected complete official single-file BF16 checkpoint')
    lock = (checkpoint / '.verification.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX)
    stats = {}
    for entry in files:
        path = checkpoint / entry['rfilename']
        st = path.stat()
        if st.st_size != entry['size']:
            raise ValueError(f'Official asset size mismatch: {path}')
        stats[path.name] = [st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino]
    cache = checkpoint / 'integrity_verified.json'
    if cache.exists():
        old = json.loads(cache.read_text())
        if old.get('official_spec_sha256') == sha256(source) and old.get('file_stats') == stats:
            return {k: v for k, v in old.items() if k != 'file_stats'}
    hashes = {}
    for entry in files:
        path = checkpoint / entry['rfilename']
        hashes[path.name] = sha256(path)
        if entry.get('lfs'):
            if hashes[path.name] != entry['lfs']['sha256']:
                raise ValueError(f'Official LFS SHA256 mismatch: {path.name}')
        else:
            data = path.read_bytes()
            if hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest() != entry['blobId']:
                raise ValueError(f'Official Git blob mismatch: {path.name}')
    result = dict(repo=spec['repo'], revision=spec['revision'], sha256=hashes,
                  official_spec_sha256=sha256(source))
    temp = cache.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(result, file_stats=stats), indent=2) + '\n')
    temp.replace(cache)
    return result
