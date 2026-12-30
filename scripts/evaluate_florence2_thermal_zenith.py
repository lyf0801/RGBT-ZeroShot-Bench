#!/usr/bin/env python3
"""Thermal Florence-2 evaluation preserving the historical RGB inference protocol."""
import numpy as np
import argparse
import hashlib
import importlib.metadata
import json
import os
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
from datasets.rgbt_grounding import split_path
from florence2_protocol import TASK, build_prompt, parse_postprocessed
from florence2_inputs import prepare_inputs
from verify_mllm_zero_shot import box_iou_float32
from rexseek_resume import read_rows,append_row

HOME = Path(os.environ.get("ZENITH_HOME",str(ROOT.parents[1])))
DATA = HOME/"RGBTGrounding/dataset_and_pretrain_model/datasets/VG"
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
MODEL = 'microsoft/Florence-2-large-ft'
REVISION = '4a12a2b54b7016a48a22037fbd62da90cd566f2a'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def gt_box(rec):
    x, y, w, h = map(int, rec[2])
    return [x, y, x + w, y + h]

def thermal_path(root,name):
    p=root/"rgbtvg/rgbtvg-images/all/ir"/name
    if p.is_file(): return p
    if p.is_symlink():
        target=os.readlink(p)
        if target.startswith("../../"):
            moved=HOME/target[len("../../"):]
            if moved.is_file(): return moved
    raise FileNotFoundError(p)

def thermal_pixels(path):
    with Image.open(path) as im:
        mode=im.mode
        if mode not in ("L","RGB","RGBA"): raise ValueError(f"Unsupported thermal mode {mode}")
        x=np.asarray(im)
    x=x[...,0] if x.ndim==3 else x
    if x.ndim!=2 or x.dtype!=np.uint8: raise ValueError("Expected stored uint8 thermal channel")
    return np.ascontiguousarray(np.repeat(x[...,None],3,axis=2)),mode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', type=Path, default=ROOT / 'checkpoints/florence2-large-ft')
    ap.add_argument('--data-root', type=Path, default=DATA / 'image_data')
    ap.add_argument('--split-root', type=Path, default=DATA / 'ref_data_shuffled')
    ap.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    ap.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--check-only', action='store_true')
    args = ap.parse_args()
    args.output = args.output.resolve()
    if args.output.is_relative_to((ROOT/"runs/custom_official_rgb").resolve()): ap.error("Historical RGB output protected")
    if args.limit is not None and args.limit <= 0:
        ap.error('--limit must be positive')
    nonempty = args.output.exists() and any(args.output.iterdir())
    if nonempty and not args.resume:
        raise FileExistsError(f'Output exists: {args.output}; use --resume')
    integrity = json.loads((args.checkpoint / 'integrity_verified.json').read_text())
    if integrity.get('repo') != MODEL or integrity.get('revision') != REVISION:
        raise ValueError('Unexpected Florence-2 checkpoint provenance')
    if 'model.safetensors' not in integrity.get('sha256', {}):
        raise ValueError('Florence-2 safetensors SHA256 was not verified')

    plans = []; images={}
    for dataset in args.datasets:
        for split in args.splits:
            ann = split_path(args.split_root, dataset, split)
            records = torch.load(ann, map_location='cpu', weights_only=False)
            full_n = len(records)
            if args.limit:
                records = records[:args.limit]
            for rec in records:
                image = thermal_path(args.data_root,rec[0])
                images[str(rec[0])]=image
                if not image.is_file():
                    raise FileNotFoundError(image)
                if not str(rec[3]).strip():
                    raise ValueError(f'Empty expression in {ann}')
            final = args.output / dataset / f'{split}_predictions.jsonl'
            partial = final.with_suffix('.jsonl.tmp')
            if final.exists() and partial.exists():
                raise ValueError(f'Both partial and final files exist: {final}')
            plans.append((dataset, split, ann, records, full_n, final, partial))
    modes={}
    for image in images.values():
        with Image.open(image) as im:
            if im.mode not in ("L","RGB","RGBA"): raise ValueError(im.mode)
            modes[im.mode]=modes.get(im.mode,0)+1
    audit=dict(splits=len(plans),records=sum(len(x[3]) for x in plans),unique_thermal_images=len(images),storage_modes=modes,input_modality="T")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    atomic(args.output.parent/(args.output.name+".preflight.json"),audit)
    print(f"Preflight passed: {audit}",flush=True)
    if args.check_only:
        return
    for name,digest in integrity["sha256"].items():
        if sha256(args.checkpoint/name)!=digest: raise ValueError(f"Checkpoint SHA mismatch: {name}")
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = dict(model=MODEL, model_revision=REVISION, checkpoint_integrity=integrity,
        official_source='microsoft/Florence-2-large-ft model card; CAPTION_TO_PHRASE_GROUNDING',
        evaluator_sha256=sha256(Path(__file__)), parser_sha256=sha256(ROOT / 'scripts/florence2_protocol.py'),
        input_modality="T",thermal_representation="first_channel_repeat3_uint8",target_dataset_training=False,preprocessing="Original thermal repeated3 -> unchanged native AutoProcessor (checkpoint768x768)",
        annotation_sha256={f"{ds}/{sp}":sha256(ann) for ds,sp,ann,*rest in plans},record_limit=args.limit,
        prompt=build_prompt('{expression}'), generation={'max_new_tokens': 1024, 'do_sample': False, 'num_beams': 3},
        parsing='official processor.post_process_generation; select returned label with maximum content-word recall against expression (ties: more label words, then earlier output); fallback first output if no lexical overlap; no GT; image-size pixel coordinates',
        metric='float32 IoU >= 0.5/0.7; invalid/degenerate boxes are misses', datasets=args.datasets, splits=args.splits)
    protocol.update(input_budget_policy='v1: preserve in-budget inputs; oversized inputs use official processor truncation=True, max_length=encoder max_position_embeddings (includes image tokens)',
                    input_helper_sha256=sha256(ROOT/'scripts/florence2_inputs.py'))
    old_protocol_path = args.output/'protocol.json'
    if args.resume and old_protocol_path.exists():
        old_protocol = json.loads(old_protocol_path.read_text())
        for key in protocol:
            if old_protocol.get(key) != protocol.get(key):
                raise ValueError(f'Incompatible resume protocol: {key}')
    atomic(args.output / 'protocol.json', protocol)
    metrics = json.loads((args.output / 'metrics.json').read_text()) if (args.output / 'metrics.json').exists() else {}
    model = processor = None
    for dataset, split, ann, records, full_n, final, partial in plans:
        saved = 0
        rows=read_rows(final if final.exists() else partial,repair_tail=not final.exists())
        saved=len(rows)
        if saved>len(records) or (final.exists() and saved!=len(records)): raise ValueError("Invalid cached row count")
        if saved<len(records) and model is None:
            processor = AutoProcessor.from_pretrained(args.checkpoint, trust_remote_code=True, local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(args.checkpoint, trust_remote_code=True,
                local_files_only=True, torch_dtype=torch.float16, use_safetensors=True).to(args.device).eval()
            atomic(args.output / 'model_runtime.json', dict(model=MODEL, revision=REVISION,
                torch_dtype='float16', processor=processor.image_processor.to_dict(),
                transformers=importlib.metadata.version('transformers')))
        final.parent.mkdir(parents=True, exist_ok=True)
        n = c50 = c70 = invalid = 0
        iou_sum = 0.0
        if rows:
            for row in rows:
                rec = records[n]
                if row.get("input_modality")!="T" or row.get("thermal_representation")!="first_channel_repeat3_uint8": raise ValueError("Resume modality mismatch")
                if row['index'] != n or row['filename'] != rec[0] or row['caption'] != str(rec[3]) or row['gt_xyxy'] != gt_box(rec):
                    raise ValueError(f'Resume annotation mismatch: {partial}:{n}')
                pred = row['pred_xyxy']
                selection=parse_postprocessed(row["postprocessed"],row["width"],row["height"],row["caption"])
                if selection["pred_xyxy"]!=pred: raise ValueError("Resume parser mismatch")
                iou = box_iou_float32(pred, row['gt_xyxy']) if pred is not None else 0.0
                if abs(iou-float(row['iou'])) > 1e-5:
                    raise ValueError(f'Resume IoU mismatch: {partial}:{n}')
                n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7); invalid += int(pred is None); iou_sum += iou
        started = time.perf_counter()
        print(f'{dataset}/{split}: starting {n}/{len(records)}', flush=True)
        with (final if final.exists() else partial).open('a', encoding='utf-8') as stream:
            for index in range(n, len(records)):
                rec = records[index]
                array,mode=thermal_pixels(thermal_path(args.data_root,rec[0]))
                image=Image.fromarray(array,mode="RGB")
                if not np.array_equal(np.asarray(image),array): raise ValueError("Pixel conversion mismatch")
                width, height = image.size
                prompt = build_prompt(str(rec[3]))
                max_context = model.config.text_config.max_position_embeddings
                inputs, input_context = prepare_inputs(processor, image, prompt, max_context)
                if input_context['text_truncated']:
                    print(f'{dataset}/{split} index={index} input text truncated: '
                          f'{input_context["original_text_tokens"]} -> {input_context["input_text_tokens"]} tokens '
                          f'(+{input_context["image_tokens"]} image tokens; encoder limit={max_context})', flush=True)
                for key, value in list(inputs.items()):
                    if torch.is_tensor(value):
                        inputs[key] = value.to(args.device, dtype=torch.float16) if value.is_floating_point() else value.to(args.device)
                with torch.inference_mode():
                    generated = model.generate(**inputs, max_new_tokens=1024, do_sample=False, num_beams=3)
                text = processor.batch_decode(generated, skip_special_tokens=False)[0]
                parsed = processor.post_process_generation(text, task=TASK, image_size=(width, height))
                selection = parse_postprocessed(parsed, width, height, str(rec[3]))
                pred = selection['pred_xyxy']
                gt = gt_box(rec)
                iou = box_iou_float32(pred, gt) if pred is not None else 0.0
                n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7); invalid += int(pred is None); iou_sum += iou
                append_row(stream,dict(index=index, filename=rec[0], caption=str(rec[3]), input_phrase=str(rec[3]),
                    width=width, height=height, gt_xyxy=gt, response=text, postprocessed=parsed,
                    selected_label=selection['selected_label'], selected_index=selection['selected_index'],
                    pred_xyxy=pred,iou=iou,input_context=input_context,input_modality="T",thermal_representation="first_channel_repeat3_uint8",thermal_storage_mode=mode,thermal_pixels_sha256=hashlib.sha256(array.tobytes()).hexdigest()))
                if n % 20 == 0 or n == len(records):
                    os.fsync(stream.fileno())
                    print(f'{dataset}/{split} {n}/{len(records)} Acc50={100*c50/n:.2f} Acc70={100*c70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s', flush=True)
        if partial.exists(): partial.replace(final)
        metrics.setdefault(dataset, {})[split] = dict(n=n, full_split_n=full_n,complete=n==full_n, correct50=c50, correct70=c70,
            invalid=invalid, acc50=c50/max(n, 1), acc70=c70/max(n, 1), mean_iou=iou_sum/max(n, 1), seconds=time.perf_counter()-started,
            annotation_sha256=sha256(ann), prediction_file=str(final))
        atomic(args.output / 'metrics.json', metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
