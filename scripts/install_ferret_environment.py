#!/usr/bin/env python3
"""Install the author's pinned Transformers source into the Ferret environment."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import requests
ROOT=Path(__file__).resolve().parents[1]
def main():
    env=ROOT/'.venvs/ferret'
    if not (env/'bin/python').exists():
        subprocess.run([str(ROOT.parents[1]/'miniconda3/envs/pytorch2.3.1/bin/python'),
                        '-m','venv','--system-site-packages',str(env)],check=True)
    url='https://codeload.github.com/huggingface/transformers/tar.gz/cae78c46'
    r=requests.get(url,timeout=120);r.raise_for_status()
    source=ROOT/'runs/setup_ferret/transformers-source'
    source.mkdir(parents=True,exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(r.content)) as archive:
        for member in archive.getmembers():
            parts=Path(member.name).parts
            if len(parts)<2:
                continue
            member.name=str(Path(*parts[1:]))
            destination=(source/member.name).resolve()
            if not destination.is_relative_to(source.resolve()) or member.issym() or member.islnk():
                raise ValueError('Unexpected archive member')
            archive.extract(member,source)
    (ROOT/'runs/setup_ferret/transformers_provenance.json').write_text(json.dumps(
        dict(url=url,archive_sha256=hashlib.sha256(r.content).hexdigest()),indent=2)+'\n')
    subprocess.run([str(env/'bin/python'),'-m','pip','install','--index-url',
        'https://pypi.org/simple','--no-build-isolation',str(source),'accelerate==0.21.0',
        'tokenizers>=0.13.3,<0.14','huggingface-hub<1','sentencepiece==0.1.99',
        'numpy<2','einops','shortuuid'],check=True)
if __name__=='__main__':
    main()
