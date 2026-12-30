"""Exercise a single native RGB request and compare it with the published prediction."""
import json
import math
import os
from pathlib import Path
import secrets
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = json.loads((ROOT/'configs/smoke_rgb.json').read_text())
ONE_WORKER = set('artemis cogcom covlm gemma4_e4b lenna ufo vlxseek wevisone youtuvl'.split())
DIRECT = set('cogagent locus ophrg visionreasoner'.split())


def plan(model, launcher, tag):
    runs = ROOT/'runs'
    out = runs/'smoke'/model/tag
    args = ['--datasets', 'rgbtvg_flir', '--splits', 'test', '--limit', '1']
    if model == 'glip_l':
        args[1] = 'flir'
        args += ['--workers','0']
    if model in DIRECT:
        args = ['--first-test-request']
    if model in ONE_WORKER:
        args += ['--workers','1']
    if model == 'treevgr':
        args = ['--first-test-request']
        out = runs / 'custom_official_rgb' / model / tag
    if model.startswith('qwen') or model in ('cogvlm', 'groma', 'deepeyes', 'groundinggpt', 'keye15', 'treevgr'):
        args += ['--output', str(out)]
    return out, args


def compare(model, out):
    path = out/('flir/rgb/test.jsonl' if model=='glip_l' else 'rgbtvg_flir/test_predictions.jsonl')
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(records) != 1:
        raise ValueError(f'Expected one request, got {len(records)}')
    for extra in [*out.glob('*/*_predictions.jsonl'), *out.glob('*/rgb/*.jsonl')]:
        if extra != path and extra.stat().st_size:
            raise ValueError(f'Unexpected split {extra}')
    row = records[0]
    if row.get('dataset','rgbtvg_flir') not in ('rgbtvg_flir','flir') or row.get('split','test')!='test':
        raise ValueError('Wrong dataset or split')
    if str(row.get('modality','rgb')).lower() != 'rgb':
        raise ValueError('Expected RGB')
    for k, alt in [('index','img_id'),('filename','filename'),('caption','expression'),('gt_xyxy','bbox_gt')]:
        expected = REFERENCE[k]
        if k == 'caption':
            if model=='oneref':
                expected = expected.lower()
            if model in ('groma','cogvlm'):
                alt='input_phrase'
        if row.get(k,row.get(alt)) != expected:
            raise ValueError(f'Request identity mismatch for {k}')
    box = row['bbox_pred' if model=='glip_l' else 'pred_xyxy']
    ref = REFERENCE['predictions'][model]
    expected = ref['pred_xyxy']
    if box is not None and (len(box)!=4 or not all(math.isfinite(x) for x in box)):
        raise ValueError('Malformed box')
    if not 0 <= row['iou'] <= 1:
        raise ValueError('Malformed IoU')
    delta = None if box is None or expected is None else max(abs(a-b) for a,b in zip(box,expected))
    return dict(model=model,filename=REFERENCE['filename'],index=0,box=box,expected=expected,
                iou=row['iou'],reference_iou=ref['iou'],max_abs_pixels=delta,
                exact_box=box==expected,exact_iou=row['iou']==ref['iou'],
                status='no_box' if box is None else 'match' if box==expected and row['iou']==ref['iou'] else 'different')


def run(model, launcher, dry_run=False):
    tag = 'smoke_'+secrets.token_hex(6)
    out,args = plan(model,launcher,tag)
    cmd = [sys.executable,str(ROOT/'run.py'),model,'rgb','--',*args]
    print('Single request',shlex.join(cmd),'\nOutput',out,flush=True)
    if dry_run:
        return
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES','0')
    if not gpu.strip() or ',' in gpu or gpu == '-1':
        raise SystemExit('Set CUDA_VISIBLE_DEVICES to one GPU')
    out.parent.mkdir(parents=True,exist_ok=True)
    if os.path.lexists(out):
        raise FileExistsError(out)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, TASK_RUN_ID=tag, TASK_OUTPUT=str(out),
               WORKERS='1', TREEVGR_GPUS='0', GEMMA4_WORKERS='1', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', PYTHONUNBUFFERED='1')
    subprocess.run(cmd,cwd=ROOT,env=env,check=True)
    result = compare(model,out)
    (out/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    if result['status']!='match':
        raise SystemExit(3)

