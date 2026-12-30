#!/usr/bin/env python3
"""Official Kosmos-2 thermal-only referring-expression grounding evaluation."""
import argparse, fcntl, hashlib, json, time, os
import numpy as np
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
import transformers
from PIL import Image
from datasets.rgbt_grounding import split_path
from rexseek_resume import append_row, atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32

HOME=ROOT.parents[1]
DATA=HOME/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
REVISION = 'e91cfbcb4ce051b6a55bfb5f96165a3bbf5eb82c'

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()

def thermal_path(root,name):
    p=root/'rgbtvg/rgbtvg-images/all/ir'/name
    if p.is_file():return p
    if p.is_symlink():
        t=os.readlink(p)
        if t.startswith('../../'):
            q=HOME/t[len('../../'):]
            if q.is_file():return q
    raise FileNotFoundError(p)
def thermal_image(path):
    with Image.open(path) as im:a=np.asarray(im)
    if a.ndim==3:a=a[...,0]
    if a.ndim!=2 or a.dtype!=np.uint8:raise ValueError('Expected uint8 thermal channel')
    a=np.ascontiguousarray(np.repeat(a[...,None],3,axis=2))
    return Image.fromarray(a),hashlib.sha256(a.tobytes()).hexdigest()

def gt_box(rec):
    x, y, w, h = map(int, rec[2])
    return [x, y, x + w, y + h]

def select_entity(entities, phrase):
    """Select the entity matching the REC expression using text alone."""
    target = ' '.join(phrase.lower().split()).strip(' .!?')
    ranked = []
    for entity in entities or []:
        label, _span, boxes = entity
        norm = ' '.join(str(label).lower().split()).strip(' .!?')
        if not boxes:
            continue
        if norm == target:
            score = 3
        elif target and (target in norm or norm in target):
            score = 2
        else:
            a, b = set(target.split()), set(norm.split())
            score = len(a & b) / max(len(a), 1)
        ranked.append((score, boxes[0]))
    if not ranked:
        return None
    ranked.sort(key=lambda x: x[0], reverse=True)
    # Avoid returning an unrelated generated entity if the expression was not grounded.
    if ranked[0][0] < 0.5:
        return None
    x1, y1, x2, y2 = map(float, ranked[0][1])
    return [x1, y1, x2, y2]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=ROOT/'checkpoints/kosmos-2')
    p.add_argument('--data-root', type=Path, default=DATA/'image_data')
    p.add_argument('--split-root', type=Path, default=DATA/'ref_data_shuffled')
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    p.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    if transformers.__version__ != '4.38.2':
        raise RuntimeError('Use .venvs/kosmos2/bin/python (transformers==4.38.2). The previous 4.57.1 runtime produced degenerate boxes.')
    if a.limit is not None and a.limit <= 0:
        p.error('--limit must be positive')
    required = ('config.json', 'generation_config.json', 'preprocessor_config.json',
                'tokenizer.json', 'tokenizer_config.json', 'sentencepiece.bpe.model',
                'model.safetensors', 'integrity_verified.json')
    for name in required:
        if not (a.model/name).is_file():
            raise FileNotFoundError(f'{a.model/name}; complete the Kosmos-2 checkpoint download first')
    plans, annotations = [], {}
    for ds in a.datasets:
        for sp in a.splits:
            ann = split_path(a.split_root, ds, sp)
            records = torch.load(ann, map_location='cpu', weights_only=False)
            total = len(records)
            if a.limit:
                records = records[:a.limit]
            for rec in records:
                image_path = thermal_path(a.data_root,rec[0])
                if not image_path.is_file():
                    raise FileNotFoundError(image_path)
                if not str(rec[3]).strip():
                    raise ValueError(f'Empty referring expression in {ann}')
            annotations[f'{ds}/{sp}'] = sha256(ann)
            plans.append((ds, sp, records, total))
    print(f'Preflight passed: {len(plans)} splits, {sum(len(x[2]) for x in plans)} records', flush=True)
    if a.check_only:
        return
    a.output = a.output.resolve()
    if a.output.is_relative_to((ROOT/'runs/custom_official_rgb').resolve()):p.error('RGB output protected')
    if a.output.exists() and any(a.output.iterdir()) and not a.resume:
        raise FileExistsError(f'Output exists: {a.output}; use --resume')
    a.output.mkdir(parents=True, exist_ok=True)
    lock = (a.output/'.evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    integrity = json.loads((a.model/'integrity_verified.json').read_text())
    if integrity.get('repo')!='microsoft/kosmos-2-patch14-224' or integrity.get('revision')!=REVISION:raise ValueError('Checkpoint identity mismatch')
    for name,h in integrity['sha256'].items():
        if sha256(a.model/name)!=h:raise ValueError('Checkpoint SHA mismatch: '+name)
    manifest = dict(evaluator_sha256=sha256(Path(__file__)),model='microsoft/kosmos-2-patch14-224', weight_revision=REVISION,
        weight_integrity=integrity, input_modality='T', official_input_size='224x224',
        preprocessing='original uint8 thermal first channel repeated3; official Kosmos-2 processor resize/normalize224',
        prompt='<grounding><phrase> {expression}</phrase>',
        generation=dict(max_new_tokens=128, do_sample=False, use_cache=True),
        output_policy='official Kosmos-2 patch_index grounding parser; text-only matching to target phrase; normalized xyxy scaled to original image',
        protocol_version=2, runtime=dict(transformers=transformers.__version__, torch=torch.__version__),
        precision='FP32', invalid_policy='count as miss; no GT selection',
        annotations=annotations, limit=a.limit, iou='float32 continuous xyxy; >=0.5 and >=0.7')
    protocol = a.output/'protocol.json'
    if protocol.exists():
        old = json.loads(protocol.read_text())
        for k, v in manifest.items():
            if old.get(k) != v:
                raise ValueError(f'Protocol mismatch: {k}; use a separate output')
    else:
        atomic_json(protocol, manifest)
    from transformers import AutoModelForVision2Seq, AutoProcessor
    model=processor=None
    metrics_path = a.output/'metrics.json'
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    for ds, sp, records, total in plans:
        pred_path = a.output/ds/f'{sp}_predictions.jsonl'
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        rows = read_rows(pred_path, repair_tail=True)
        if len(rows) > len(records):
            raise ValueError(f'Too many cached rows: {pred_path}')
        n = c50 = c70 = invalid = 0
        iou_sum = 0.0
        for i, row in enumerate(rows):
            rec = records[i]
            gt = gt_box(rec)
            if row.get('modality')!='T' or row.get('caption')!=str(rec[3]) or row.get('index') != i or row.get('filename') != rec[0] or row.get('gt_xyxy') != gt:
                raise ValueError(f'Resume sample mismatch: {pred_path}:{i}')
            pred = row.get('pred_xyxy')
            iou = box_iou_float32(pred, gt) if pred else 0.0
            n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
            invalid += int(pred is None); iou_sum += iou
        started = time.perf_counter()
        print(f'{ds}/{sp}: resuming {n}/{len(records)}', flush=True)
        with pred_path.open('a', encoding='utf-8') as out:
            for i in range(n, len(records)):
                rec = records[i]
                image_path = thermal_path(a.data_root,rec[0])
                image,pixel_sha=thermal_image(image_path)
                if model is None:
                    model,info = AutoModelForVision2Seq.from_pretrained(str(a.model), torch_dtype=torch.float32,
                        low_cpu_mem_usage=True, local_files_only=True,output_loading_info=True)
                    if any(info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")):raise RuntimeError(info)
                    model=model.to(a.device).eval()
                    atomic_json(a.output/"loading_info.json",dict(loading_info=info,dtype=str(model.dtype),parameter_count=sum(p.numel() for p in model.parameters())))
                    processor = AutoProcessor.from_pretrained(str(a.model), local_files_only=True)

                w, h = image.size
                phrase = ' '.join(str(rec[3]).split())
                # Microsoft's official REC example uses the target expression
                # directly inside a grounding phrase; processor adds image tokens.
                prompt = f'<grounding><phrase> {phrase}</phrase>'
                # The official processor inserts the image token at the start
                # of the text; preserve the model-card prompt and tokenizer path.
                inputs = processor(text=prompt, images=image, return_tensors='pt')
                inputs = {k: v.to(a.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
                if 'pixel_values' in inputs:
                    inputs['pixel_values'] = inputs['pixel_values'].to(torch.float32)
                if not (a.output/'first_input_geometry.json').exists():atomic_json(a.output/'first_input_geometry.json',dict(original_size=[w,h],pixel_values_shape=list(inputs['pixel_values'].shape)))
                with torch.inference_mode():
                    output = model.generate(**inputs, max_new_tokens=128, do_sample=False, use_cache=True)
                raw = processor.batch_decode(output, skip_special_tokens=False)[0]
                # Official model-card postprocessing receives the full decoded
                # sequence and strips the image prefix at </image>.
                parsed_text, entities = processor.post_process_generation(raw)
                norm_box = select_entity(entities, phrase)
                pred = None if norm_box is None else [norm_box[0]*w, norm_box[1]*h, norm_box[2]*w, norm_box[3]*h]
                gt = gt_box(rec)
                iou = box_iou_float32(pred, gt) if pred else 0.0
                append_row(out, dict(modality='T',thermal_pixels_sha256=pixel_sha,index=i, filename=rec[0], caption=str(rec[3]), width=w, height=h,
                    prompt=prompt, response=raw, parsed_text=parsed_text, entities=entities,
                    pred_xyxy=pred, gt_xyxy=gt, iou=iou))
                n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
                invalid += int(pred is None); iou_sum += iou
                if n % 20 == 0 or n == len(records):
                    print(f'{ds}/{sp} {n}/{len(records)} Acc50={100*c50/n:.2f} Acc70={100*c70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s', flush=True)
        metrics.setdefault(ds, {})[sp] = dict(n=n, full_split_n=total, complete=n == total,
            correct50=c50, correct70=c70, invalid=invalid, acc50=c50/max(n,1),
            acc70=c70/max(n,1), mean_iou=iou_sum/max(n,1), prediction_file=str(pred_path))
        atomic_json(metrics_path, metrics)
    print(json.dumps(metrics, indent=2), flush=True)

if __name__ == '__main__':
    main()
