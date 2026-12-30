#!/usr/bin/env python3
"""Resumable parallel HTTP ranges with official Hugging Face LFS SHA256 verification."""
import argparse
import concurrent.futures
import hashlib
import json
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests


def get(url, **kwargs):
    kwargs.setdefault('headers', {'Accept-Encoding': 'identity'})
    for attempt in range(8):
        try:
            result = requests.get(url, **kwargs)
            result.raise_for_status()
            return result
        except requests.RequestException:
            if attempt == 7:
                raise
            time.sleep(min(2**attempt, 15))


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo')
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--revision', help='Pin an official repository commit (default: current main)')
    parser.add_argument('--direct-cdn', action='store_true',
                        help='Resolve through HF, then bypass HTTP proxies for the signed official CDN URL')
    parser.add_argument('--files', nargs='+', help='Only download these exact repository filenames')
    parser.add_argument('--subfolder', default='', help='Download one repository subfolder into the output root')
    parser.add_argument('--repo-type', choices=['model', 'space'], default='model')
    parser.add_argument('--no-manifest', action='store_true', help='Parent process will validate all files and write the final integrity manifest')
    args = parser.parse_args()
    revision_path = f'/revision/{args.revision}' if args.revision else ''
    response = get(f'https://huggingface.co/api/{args.repo_type}s/{args.repo}{revision_path}?blobs=true', timeout=60)
    response.raise_for_status()
    metadata = response.json()
    revision = metadata['sha']
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.no_manifest:
        (args.output/'download_provenance.json').write_text(json.dumps(dict(repo=args.repo, revision=revision), indent=2))
    verified = {}
    for item in sorted(metadata['siblings'], key=lambda item: bool(item.get('lfs'))):
        remote_name = item['rfilename']
        prefix = args.subfolder.strip('/')
        if prefix and not remote_name.startswith(prefix + '/'):
            continue
        name = remote_name[len(prefix)+1:] if prefix else remote_name
        if args.files and name not in args.files:
            continue
        if not name.endswith(('.safetensors', '.json', '.py', '.txt', '.model', '.bin', '.pth', '.jinja')) or '/' in name:
            continue
        if name == 'training_args.bin':
            continue
        target = args.output/name
        repo_prefix = 'spaces/' if args.repo_type == 'space' else ''
        url = f'https://huggingface.co/{repo_prefix}{args.repo}/resolve/{revision}/{remote_name}'
        lfs = item.get('lfs')
        if not lfs:
            if not target.exists():
                r = get(url, timeout=60); target.write_bytes(r.content)
            continue
        size, expected = lfs['size'], lfs['sha256']
        if target.exists() and target.stat().st_size == size and digest(target) == expected:
            print(f'Verified existing: {name}', flush=True)
            verified[name] = expected
            continue
        parts = args.output/'.http_parts'/name
        parts.mkdir(parents=True, exist_ok=True)
        chunk_size = 16*1024**2
        ranges = [(i, start, min(start+chunk_size, size)-1)
                  for i, start in enumerate(range(0, size, chunk_size))]
        cdn_url = None
        if args.direct_cdn:
            response = get(url+f'?download=true&resolve={time.time_ns()}',
                           allow_redirects=False, timeout=60)
            cdn_url = response.headers.get('Location')
            host = urlsplit(cdn_url or '').hostname or ''
            if not cdn_url or urlsplit(cdn_url).scheme != 'https' or not (
                    host.endswith('.hf.co') or host.endswith('.huggingface.co')
                    or host.endswith('.xethub.hf.co')):
                raise RuntimeError(f'Expected a signed official HTTPS CDN redirect for {name}')

        def fetch(job):
            i, start, end = job
            path = parts/f'{i:05d}'
            if path.exists() and path.stat().st_size == end-start+1:
                return
            for attempt in range(20):
                try:
                    # Distinct query avoids proxies reusing another Range response.
                    if cdn_url:
                        # Direct connections avoid a proxy caching one Range as another.
                        with requests.Session() as session:
                            session.trust_env = False
                            r = session.get(cdn_url, headers={'Range':f'bytes={start}-{end}', 'Accept-Encoding':'identity'}, timeout=(15, 120))
                    else:
                        r = requests.get(url+f'?part={i}&retry={attempt}', headers={'Range':f'bytes={start}-{end}', 'Accept-Encoding':'identity'}, timeout=(30, 120))
                    r.raise_for_status()
                    if r.status_code != 206 or len(r.content) != end-start+1:
                        raise ValueError(f'Bad Range response: {r.status_code}, {len(r.content)}')
                    temp = path.with_suffix('.tmp'); temp.write_bytes(r.content); temp.replace(path)
                    return
                except Exception:
                    if attempt == 19:
                        raise
                    time.sleep(min(2**attempt, 30))
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(fetch, job) for job in ranges]
            for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
                future.result()
                if done % 10 == 0 or done == len(ranges):
                    print(f'{name}: {done}/{len(ranges)} ranges', flush=True)
        temporary = target.with_suffix(target.suffix+'.verified-download')
        with temporary.open('wb') as stream:
            for i, _, _ in ranges:
                with (parts/f'{i:05d}').open('rb') as part:
                    for block in iter(lambda: part.read(4*1024**2), b''):
                        stream.write(block)
        actual = digest(temporary)
        if actual != expected:
            raise RuntimeError(f'{name}: SHA256 {actual} != {expected}')
        temporary.replace(target)
        verified[name] = actual
        print(f'Verified SHA256: {name} {actual}', flush=True)
    if not args.no_manifest:
        (args.output/'integrity_verified.json').write_text(json.dumps(dict(
            repo=args.repo, revision=revision, sha256=verified, selected_files=args.files), indent=2)+'\n')
    print('Download and integrity checks complete', flush=True)


if __name__ == '__main__':
    main()
