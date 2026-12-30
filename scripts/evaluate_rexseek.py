#!/usr/bin/env python3
"""Official RexSeek-3B RGB evaluation with externally generated proposals."""
import argparse, json, os, sys, time
from pathlib import Path
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'vendor' / 'RexSeek'))
sys.path.insert(0, str(ROOT))
from datasets.rgbt_grounding import split_path
from rexseek_protocol import parse_object_indices, indices_to_box
from verify_mllm_zero_shot import box_iou_float32
from rexseek_resume import read_rows, append_row, atomic_json, validate_prefix

DATA = Path('../dataset_and_pretrain_model/datasets/VG')
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
REVISION = '10b3661c71bae890315f471d97a055e22fad4bb9'

def gt_box(r):
    x, y, w, h = map(int, r[2]); return [x, y, x+w, y+h]

def save_metrics(out, ds, sp, rows):
    metrics = {'dataset':ds, 'split':sp, 'count':len(rows),
               'acc50':sum(r['iou']>=.5 for r in rows)/max(len(rows),1),
               'acc70':sum(r['iou']>=.7 for r in rows)/max(len(rows),1),
               'invalid':sum(r['pred_xyxy'] is None for r in rows)}
    atomic_json(out.parent/f'{sp}_metrics.json', metrics)
    print(json.dumps(metrics), flush=True)


def saved_predictions(out, recs):
    tmp = out.with_suffix('.jsonl.tmp')
    saved = out if out.exists() else tmp
    rows = read_rows(saved, repair_tail=(saved == tmp))
    expected = [{'index':i, 'filename':r[0], 'caption':str(r[3]), 'gt_xyxy':gt_box(r)}
                for i, r in enumerate(recs)]
    validate_prefix(rows, expected, ('index','filename','caption','gt_xyxy'), saved)
    if any('iou' not in row or 'pred_xyxy' not in row for row in rows):
        raise ValueError(f'Incomplete prediction record: {saved}')
    if out.exists() and len(rows) != len(recs):
        raise ValueError(f'Completed output length mismatch: {out}')
    return rows

def read_proposals(path):
    out = {}
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            row = json.loads(line); key = f"{row['dataset']}/{row['split']}/{row['index']}"
            if key in out: raise ValueError(f'duplicate proposal key: {key}')
            out[key] = row
    return out

def verify_loaded_weights(model, checkpoint):
    """Check representative native weights, especially the delayed CLIP tower."""
    from safetensors import safe_open
    index = json.loads((checkpoint/'model.safetensors.index.json').read_text())['weight_map']
    state = model.state_dict()
    if any(value.is_meta for value in state.values()):
        raise RuntimeError('Model contains unmaterialized meta tensors')
    keys = [
        'vision_tower.vision_tower.vision_model.embeddings.class_embedding',
        'vision_tower.vision_tower.vision_model.encoder.layers.23.layer_norm2.weight',
        'model.layers.0.input_layernorm.weight',
    ]
    for key in keys:
        with safe_open(str(checkpoint/index[key]), framework='pt', device='cpu') as f:
            expected = f.get_tensor(key).to(dtype=state[key].dtype)
        if not torch.equal(expected, state[key].detach().cpu()):
            raise RuntimeError(f'Released checkpoint weight not restored: {key}')
    print(f'Native checkpoint weights verified: {len(keys)} tensors; no meta tensors', flush=True)
    return keys

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, default=ROOT/'checkpoints/rexseek-3b')
    p.add_argument('--proposal-file', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--data-root', type=Path, default=DATA/'image_data')
    p.add_argument('--split-root', type=Path, default=DATA/'ref_data_shuffled')
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    p.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    p.add_argument('--limit', type=int); p.add_argument('--device', default='cuda:0')
    p.add_argument('--resume', action='store_true'); p.add_argument('--check-only', action='store_true')
    a = p.parse_args(); a.output = a.output.resolve(); proposals = read_proposals(a.proposal_file)
    integrity = json.loads((a.checkpoint/'integrity_verified.json').read_text())
    if integrity.get('repo') != 'IDEA-Research/RexSeek-3B' or integrity.get('revision') != REVISION:
        raise ValueError('unexpected RexSeek checkpoint revision')
    nonempty = a.output.exists() and any(
        path.name != 'proposals.jsonl' for path in a.output.iterdir()
    )
    if nonempty and not a.resume: raise FileExistsError(f'Output exists: {a.output}; use --resume')
    plans=[]
    for ds in a.datasets:
      for sp in a.splits:
        recs=torch.load(split_path(a.split_root, ds, sp), map_location='cpu', weights_only=False)
        if a.limit: recs=recs[:a.limit]
        for index, r in enumerate(recs):
            key=f'{ds}/{sp}/{index}'
            if key not in proposals: raise FileNotFoundError(f'no proposal row for {key}')
            proposal=proposals[key]
            if proposal['filename'] != r[0] or proposal['expression'] != str(r[3]):
                raise ValueError(f'proposal identity mismatch for {key}')
            if not (a.data_root/'rgbtvg/rgbtvg-images/all/rgb'/r[0]).is_file(): raise FileNotFoundError(r[0])
        plans.append((ds,sp,recs))
    print(f'Preflight passed: {len(plans)} splits, {sum(len(x[2]) for x in plans)} records', flush=True)
    if a.check_only: return
    a.output.mkdir(parents=True, exist_ok=True)
    pending = []
    for ds, sp, recs in plans:
        out = a.output/ds/f'{sp}_predictions.jsonl'
        rows = saved_predictions(out, recs)
        if len(rows) == len(recs):
            out.parent.mkdir(parents=True, exist_ok=True)
            if not out.exists():
                tmp = out.with_suffix('.jsonl.tmp')
                tmp.touch(exist_ok=True)
                tmp.replace(out)
            save_metrics(out, ds, sp, rows)
            print(f'Skipping completed {ds}/{sp}', flush=True)
        else:
            pending.append((ds, sp, recs))
    if not pending:
        print(f'All evaluations already complete: {a.output}', flush=True)
        return
    from rexseek.builder import load_rexseek_model
    from rexseek.model.architecture.rexseek import RexSeekQwenConfig
    from rexseek.utils.inference_utils import prepare_input_for_rexseek, modify_processor_resolution
    template={'SYSTEM': '<|im_start|>system\n{system}<|im_end|>\n', 'INSTRUCTION':'<|im_start|>user\n{input}<|im_end|>\n<|im_start|>assistant\n', 'SUFFIX':'<|im_end|>', 'SUFFIX_AS_EOS':True, 'SEP':'\n', 'STOP_WORDS':['<|im_end|>','<|endoftext|>']}
    # Bind the model to the requested device; the official builder maps the
    # whole model there whenever the device is not the literal ``cuda``.
    config = RexSeekQwenConfig.from_pretrained(str(a.checkpoint))
    config.mm_vision_tower = str(ROOT/'checkpoints/clip-vit-large-patch14-336')
    tokenizer, model, processor, _ = load_rexseek_model(
        str(a.checkpoint), device_map='auto', device=a.device, config=config,
        # Materialize CLIP before loading so the released vision weights in
        # this checkpoint are restored rather than silently discarded.
        delay_load=False
    )
    checked_weights = verify_loaded_weights(model, a.checkpoint)
    (a.output/'runtime.json').write_text(json.dumps({
        'method': 'GroundingDINO proposals + RexSeek-3B',
        'checkpoint_revision': REVISION, 'device': a.device,
        'weights_dtype': 'float16', 'autocast_dtype': 'bfloat16',
        'clip_size': 336, 'auxiliary_size': 768,
        'verified_native_tensors': checked_weights,
        'proposal_file': str(a.proposal_file.resolve()),
        'datasets': a.datasets, 'splits': a.splits, 'limit': a.limit,
    }, indent=2)+'\n')
    processor, crop = modify_processor_resolution(processor, img_size_clip=336, image_size_aux=768)
    model.eval(); model_device=torch.device(a.device)
    for ds,sp,recs in pending:
      out=a.output/ds/f'{sp}_predictions.jsonl'; out.parent.mkdir(parents=True,exist_ok=True); tmp=out.with_suffix('.jsonl.tmp')
      rows = saved_predictions(out, recs)
      start = n = len(rows)
      c50=sum(r['iou']>=.5 for r in rows); c70=sum(r['iou']>=.7 for r in rows)
      invalid=sum(r['pred_xyxy'] is None for r in rows); started=time.time()
      print(f'Resuming {ds}/{sp}: {start}/{len(recs)} completed', flush=True)
      with tmp.open('a',encoding='utf-8') as f:
       for i in range(start,len(recs)):
        r=recs[i]; path=a.data_root/'rgbtvg/rgbtvg-images/all/rgb'/r[0]; boxes=proposals[f'{ds}/{sp}/{i}']['candidate_boxes'][:100]
        question=f'Please detect {str(r[3]).replace(chr(10)," ").strip()} in this image. Answer the question with object indexes.'
        inp=prepare_input_for_rexseek(str(path),processor,tokenizer,boxes,question,crop,template)
        tensors={k:v.to(model_device,non_blocking=True) for k,v in inp.items()}; tensors['pixel_values']=tensors['pixel_values'].half(); tensors['pixel_values_aux']=tensors['pixel_values_aux'].half(); tensors['gt_boxes']=tensors['gt_boxes'].half()
        input_ids = tensors.pop('input_ids')
        with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            ids=model.generate(input_ids, **tensors, do_sample=False,
                               num_beams=1, max_new_tokens=512,
                               temperature=0.0, top_p=None, use_cache=True)
        response=tokenizer.batch_decode(ids,skip_special_tokens=False)[0].strip(); idx=parse_object_indices(response,len(boxes)); pred=indices_to_box(idx,boxes); gt=gt_box(r); iou=box_iou_float32(pred,gt) if pred else 0.0
        append_row(f, {'index':i,'filename':r[0],'caption':str(r[3]),'input_phrase':str(r[3]),'gt_xyxy':gt,'candidate_boxes':boxes,'selected_indices':idx,'pred_xyxy':pred,'iou':iou,'response':response})
        n+=1; c50+=int(iou>=.5); c70+=int(iou>=.7); invalid+=int(pred is None)
        if (i+1)%20==0: print(f'{ds}/{sp} {i+1}/{len(recs)} Acc50={100*c50/max(n,1):.2f} Acc70={100*c70/max(n,1):.2f} invalid={invalid} elapsed={time.time()-started:.1f}s',flush=True)
      tmp.replace(out)
      save_metrics(out, ds, sp, read_rows(out))
    print(f'Completed: {a.output}',flush=True)
if __name__=='__main__': main()
