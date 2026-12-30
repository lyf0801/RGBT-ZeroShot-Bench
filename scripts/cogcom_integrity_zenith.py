"""Verify the pinned official SAT archive, extracted tensors and author code."""
import fcntl
import hashlib
import json
from pathlib import Path

REPO = 'qijimrc/CogCoM'
REVISION = '32c4c557bb639064a2773266ff3c73efeab01480'
ARCHIVE_SHA256 = '0315ae06c2485be1b806de73e1a3924007a89ea79906d883b788a3f71cf33753'
SOURCE_REVISION = '97b001b7c98bc00f40270f966879d1cafe62fe3e'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(data)
    return h.hexdigest()


def verify(checkpoint, root):
    root, checkpoint = Path(root), Path(checkpoint)
    spec_path = checkpoint / 'official_assets.json'
    spec = json.loads(spec_path.read_text())
    if (spec['repo'], spec['revision'], spec['archive_sha256']) != (REPO, REVISION, ARCHIVE_SHA256):
        raise ValueError('Unexpected official CogCoM archive identity')
    source_path = root / 'configs/references/cogcom/source_manifest.json'
    source = json.loads(source_path.read_text())
    if source['revision'] != SOURCE_REVISION:
        raise ValueError('Unexpected CogCoM source revision')
    for name, expected in source['file_sha256'].items():
        if sha256(root / 'vendor/CogCoM_zenith' / name) != expected:
            raise ValueError(f'Author CogCoM source changed: {name}')
    tokenizer = root / 'checkpoints/cogcom-vicuna-tokenizer'
    token_spec = json.loads((tokenizer / 'official_assets.json').read_text())
    for name, expected in token_spec['file_sha256'].items():
        if sha256(tokenizer / name) != expected:
            raise ValueError(f'Tokenizer changed: {name}')
    lock = (checkpoint / '.verification.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX)
    stats = {}
    for name in spec['file_sha256']:
        st = (checkpoint / name).stat()
        stats[name] = [st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino]
    signature = dict(spec_sha256=sha256(spec_path), source_manifest_sha256=sha256(source_path),
                     tokenizer_manifest_sha256=sha256(tokenizer / 'official_assets.json'))
    cache = checkpoint / 'integrity_verified.json'
    if cache.exists():
        old = json.loads(cache.read_text())
        if old.get('file_stats') == stats and old.get('signature') == signature:
            return {k: v for k, v in old.items() if k != 'file_stats'}
    for name, expected in spec['file_sha256'].items():
        if sha256(checkpoint / name) != expected:
            raise ValueError(f'Extracted CogCoM SHA256 mismatch: {name}')
    result = dict(repo=REPO, revision=REVISION, archive_sha256=ARCHIVE_SHA256,
                  source_revision=SOURCE_REVISION, signature=signature,
                  file_sha256=spec['file_sha256'], tokenizer=token_spec)
    tmp = cache.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(result, file_stats=stats), indent=2) + '\n')
    tmp.replace(cache)
    return result
