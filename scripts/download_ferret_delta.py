#!/usr/bin/env python3
"""Download Apple's Ferret-13B delta; resume HTTP ranges and validate ZIP CRC."""
import concurrent.futures, hashlib, json, time, zipfile
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parents[1]
URL='https://docs-assets.developer.apple.com/ml-research/models/ferret/ferret-13b/ferret-13b-delta.zip'
def main():
    out=ROOT/'checkpoints/ferret-13b-delta.zip'
    head=requests.head(URL,timeout=60);head.raise_for_status()
    size=int(head.headers['Content-Length']);etag=head.headers.get('ETag')
    parts=out.parent/'.ferret-13b-delta.parts';parts.mkdir(exist_ok=True)
    identity=dict(url=URL,size=size,etag=etag)
    ident=parts/'identity.json'
    if ident.exists() and json.loads(ident.read_text())!=identity:raise RuntimeError('Publisher ZIP changed')
    ident.write_text(json.dumps(identity))
    chunk=16*1024**2;jobs=[(i,s,min(s+chunk,size)-1) for i,s in enumerate(range(0,size,chunk))]
    def fetch(job):
        i,s,e=job;p=parts/f'{i:05d}'
        if p.exists() and p.stat().st_size==e-s+1:return
        for attempt in range(20):
            try:
                session=requests.Session();session.trust_env=False
                r=session.get(URL+f'?range={i}&attempt={attempt}',headers={'Range':f'bytes={s}-{e}','Accept-Encoding':'identity'},timeout=(30,120));r.raise_for_status()
                if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {s}-{e}/{size}' or len(r.content)!=e-s+1:raise RuntimeError('Incorrect byte range')
                temp=p.with_suffix('.tmp');temp.write_bytes(r.content);temp.replace(p);return
            except Exception:
                if attempt==19:raise
                time.sleep(min(2**attempt,20))
    if not out.exists():
        with concurrent.futures.ThreadPoolExecutor(max_workers=64) as pool:
            for n,f in enumerate(concurrent.futures.as_completed([pool.submit(fetch,j) for j in jobs]),1):
                f.result()
                if n%20==0 or n==len(jobs):print(f'Ferret delta {n}/{len(jobs)} ranges',flush=True)
        temp=out.with_suffix('.zip.partial')
        with temp.open('wb') as dst:
            for i,_,_ in jobs:
                with (parts/f'{i:05d}').open('rb') as src:
                    while b:=src.read(8*1024**2):dst.write(b)
        temp.replace(out)
    if out.stat().st_size!=size:raise RuntimeError('Incorrect ZIP size')
    with zipfile.ZipFile(out) as z:
        if bad:=z.testzip():raise RuntimeError(f'CRC failure: {bad}')
        for info in z.infolist():
            dest=(out.parent/info.filename).resolve()
            if not dest.is_relative_to(out.parent.resolve()):raise RuntimeError('Unsafe ZIP path')
        z.extractall(out.parent)
    h=hashlib.sha256()
    with out.open('rb') as f:
        while b:=f.read(8*1024**2):h.update(b)
    (out.parent/'ferret-13b-delta/integrity_verified.json').write_text(json.dumps(dict(**identity,sha256=h.hexdigest(),verification='HTTPS official Apple URL; ZIP CRC32 all members; local SHA256 (not publisher SHA256)'),indent=2)+'\n')
    print('Official delta ZIP complete; all member CRCs verified',flush=True)
if __name__=='__main__':main()
