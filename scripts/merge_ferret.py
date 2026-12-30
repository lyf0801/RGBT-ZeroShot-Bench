#!/usr/bin/env python3
"""Apply the official Ferret delta with the author's unmodified merge function."""
import hashlib
import json
import os
import fcntl
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'vendor/Ferret'))
from ferret_runtime import COMMIT

def main():
    base = ROOT/'checkpoints/vicuna-13b-v1.3'
    delta = ROOT/'checkpoints/ferret-13b-delta'
    target = ROOT/'checkpoints/ferret-13b'
    stage = ROOT/'checkpoints/.ferret-13b-merging'
    lock = (ROOT/'runs/setup_ferret/merge.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if target.exists():
        if not (target/'merge_provenance.json').is_file():
            raise ValueError('Existing target has no complete merge provenance')
        print('Merged checkpoint already exists; no overwrite')
        return
    vision = ROOT/'checkpoints/clip-vit-large-patch14-336'
    commit = subprocess.check_output(['git','-C',str(ROOT/'vendor/Ferret'),'rev-parse','HEAD'],text=True).strip()
    if commit != COMMIT:
        raise ValueError('Unexpected Ferret revision')
    base_identity=json.loads((base/'integrity_verified.json').read_text())
    delta_identity=json.loads((delta/'integrity_verified.json').read_text())
    config=json.loads((delta/'config.json').read_text())
    original_vision='openai/clip-vit-large-patch14-336'
    # Config-only relocation to the identical locally available official CLIP.
    config['mm_vision_tower']=str(vision.resolve())
    (delta/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    from ferret.model.apply_delta import apply_delta
    apply_delta(str(base),str(stage),str(delta))
    hashes={}
    for p in sorted(stage.glob('*.bin')):
        h=hashlib.sha256()
        with p.open('rb') as f:
            while b:=f.read(8*1024**2):
                h.update(b)
        hashes[p.name]=h.hexdigest()
    provenance=dict(source_commit=commit,base=base_identity,delta=delta_identity,
        merge='unmodified official ferret.model.apply_delta.apply_delta; FP16 addition',
        original_vision_tower=original_vision,local_vision_tower=str(vision.resolve()),
        merged_sha256=hashes)
    (stage/'merge_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    stage.rename(target)
    print('Official merge complete; merged SHA256 recorded',flush=True)

if __name__=='__main__':
    main()
