#!/usr/bin/env python3
"""Official VisCoT REC inference on RGB-T GroundBench (thermal only)."""
import argparse, fcntl, hashlib, json, os, re, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from PIL import Image
from datasets.rgbt_grounding import split_path
from rexseek_resume import append_row, atomic_json, read_rows
from viscot_scoring import score_response
from viscot_thermal_pixels import resolve_image, thermal_png

DATA = Path('../dataset_and_pretrain_model/datasets/VG')
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
REPO = 'deepcs233/VisCoT-13b-336'
REVISION = '39c0f3679494b99e606acec26eec82b089a504b0'
SOURCE_COMMIT = '83212ae474ab46b70048a6df6a386cff6589ff92'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def gt_box(rec):
    x, y, w, h = map(int, rec[2])
    return [x, y, x + w, y + h]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=ROOT / 'checkpoints/viscot-13b-336')
    p.add_argument('--clip-model', type=Path, default=ROOT / 'checkpoints/clip-vit-large-patch14-336')
    p.add_argument('--data-root', type=Path, default=DATA / 'image_data')
    p.add_argument('--split-root', type=Path, default=DATA / 'ref_data_shuffled')
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    p.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    if a.limit is not None and a.limit <= 0: p.error('--limit must be positive')
    a.output = a.output.resolve()
    if a.output.exists() and any(a.output.iterdir()) and not a.resume:
        raise FileExistsError(f'Output exists: {a.output}; use --resume')
    source = ROOT / 'vendor/Visual-CoT'
    commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != SOURCE_COMMIT: raise ValueError(f'Unexpected Visual-CoT revision: {commit}')
    for f in ('config.json', 'pytorch_model.bin.index.json', 'pytorch_model-00001-of-00003.bin',
              'pytorch_model-00002-of-00003.bin', 'pytorch_model-00003-of-00003.bin', 'tokenizer.model'):
        if not (a.model / f).is_file(): raise FileNotFoundError(a.model / f)
    for f in ('config.json', 'pytorch_model.bin', 'preprocessor_config.json'):
        if not (a.clip_model / f).is_file(): raise FileNotFoundError(a.clip_model / f)
    plans, annotations = [], {}
    for dataset in a.datasets:
        for split in a.splits:
            ann = split_path(a.split_root, dataset, split)
            records = torch.load(ann, map_location='cpu', weights_only=False)
            total = len(records)
            if a.limit: records = records[:a.limit]
            for rec in records:
                image = resolve_image(a.data_root, rec[0])
                if not image.is_file(): raise FileNotFoundError(image)
                if not str(rec[3]).strip(): raise ValueError(f'Empty expression in {ann}')
            annotations[f'{dataset}/{split}'] = sha256(ann)
            plans.append((dataset, split, records, total))
    print(f'Preflight passed: {len(plans)} splits, {sum(len(x[2]) for x in plans)} records', flush=True)
    if a.check_only: return
    a.output.mkdir(parents=True, exist_ok=True)
    lock = (a.output / '.evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = dict(model='VisCoT-13B-336', source_commit=commit, weight_repo=REPO,
        weight_revision=REVISION,
        model_shards={f: sha256(a.model / f) for f in ('pytorch_model-00001-of-00003.bin', 'pytorch_model-00002-of-00003.bin', 'pytorch_model-00003-of-00003.bin')},
        clip_checkpoint_sha256=sha256(a.clip_model / 'pytorch_model.bin'), input_modality='thermal', thermal_conversion='original uint8 first channel repeated three times; lossless PNG; no external resize',
        preprocessing='thermal repeat3 then unchanged official LLaVA 336px square-pad processor',
        prompt='official REC instruction: Locate the region this sentence describes: {expression}. Please provide the bounding box coordinates.',
        decoding='greedy, do_sample=False, num_beams=1, max_new_tokens=128',
        output_policy='official REC whole-response conversion, return original pixel coordinates without clipping',
        precision='BF16 (official evaluator)', transformers_version=__import__('transformers').__version__,
        invalid_policy='count as miss; no resampling', iou='float32 continuous xyxy on the official square-padded canvas; >=0.5 and >=0.7',
        limit=a.limit, data_root=str(a.data_root.resolve()), annotations=annotations)
    protocol = a.output / 'protocol.json'
    if protocol.exists():
        old = json.loads(protocol.read_text())
        for k, v in manifest.items():
            if old.get(k) != v: raise ValueError(f'Protocol mismatch: {k}; use fresh output or matching settings')
    else: atomic_json(protocol, manifest)
    os.environ.setdefault('TRANSFORMERS_CACHE', str(ROOT / 'checkpoints/hf_cache_viscot'))
    sys.path.insert(0, str(source))
    from llava.model.builder import load_pretrained_model
    from llava.mm_utils import tokenizer_image_token, process_images, get_model_name_from_path
    from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
    from llava.conversation import conv_templates, SeparatorStyle
    from llava.utils import disable_torch_init
    # The official config names openai/clip-vit-large-patch14-336; bind that
    # exact architecture to the already downloaded local upstream checkpoint.
    from llava.model.multimodal_encoder.clip_encoder import CLIPVisionTower
    from transformers import CLIPImageProcessor, CLIPVisionModel
    def load_local_clip(self, device_map=None):
        self.image_processor = CLIPImageProcessor.from_pretrained(str(a.clip_model))
        self.vision_tower = CLIPVisionModel.from_pretrained(str(a.clip_model))
        self.vision_tower.requires_grad_(False)
        self.is_loaded = True
    CLIPVisionTower.load_model = load_local_clip
    disable_torch_init()
    tokenizer, model, image_processor, _ = load_pretrained_model(str(a.model), None,
        'llava-viscot-13b-336', device_map='auto')
    model.eval()
    device = next(model.parameters()).device
    metrics_file = a.output / 'metrics.json'
    metrics = json.loads(metrics_file.read_text()) if metrics_file.exists() else {}
    for dataset, split, records, full_n in plans:
        pred_file = a.output / dataset / f'{split}_predictions.jsonl'
        pred_file.parent.mkdir(parents=True, exist_ok=True)
        rows = read_rows(pred_file, repair_tail=True)
        if len(rows) > len(records): raise ValueError(f'Too many cached rows: {pred_file}')
        c50 = c70 = invalid = 0; iou_sum = 0.0
        for i, row in enumerate(rows):
            rec = records[i]; gt = gt_box(rec); pred = row.get('pred_xyxy')
            if (row.get('index'), row.get('filename'), row.get('caption'), row.get('gt_xyxy')) != (i, rec[0], str(rec[3]), gt):
                raise ValueError(f'Resume sample mismatch: {pred_file}:{i}')
            score = score_response(row['response'], row['width'], row['height'], gt)
            if any(row.get(k) != v for k, v in score.items()):
                raise ValueError(f'Resume scoring mismatch: {pred_file}:{i}')
            iou = score['iou']
            c50 += iou >= .5; c70 += iou >= .7; invalid += pred is None; iou_sum += iou
        n = len(rows); start = time.perf_counter()
        print(f'{dataset}/{split}: resuming {n}/{len(records)}', flush=True)
        with pred_file.open('a', encoding='utf-8') as out:
            for i in range(n, len(records)):
                rec = records[i]; image_path = resolve_image(a.data_root, rec[0])
                image_path, thermal_hash = thermal_png(image_path)
                with Image.open(image_path) as im:
                    width, height = im.size; image = im.convert('RGB')
                prompt = f'Locate the region this sentence describes: {str(rec[3]).strip().lower()}. Please provide the bounding box coordinates.'
                conv = conv_templates['vicuna_v1'].copy()
                conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + '\n' + prompt)
                conv.append_message(conv.roles[1], None)
                input_ids = tokenizer_image_token(conv.get_prompt(), tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(device)
                image_tensor = process_images([image], image_processor, model.config)[0].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
                with torch.inference_mode():
                    output_ids = model.generate(input_ids, images=image_tensor, do_sample=False,
                        temperature=0, num_beams=1, max_new_tokens=128, use_cache=True)
                text = tokenizer.batch_decode(output_ids[:, input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
                stop = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
                if stop and text.endswith(stop): text = text[:-len(stop)].strip()
                score = score_response(text, width, height, gt_box(rec))
                pred, iou = score['pred_xyxy'], score['iou']
                append_row(out, dict(index=i, filename=rec[0], caption=str(rec[3]), width=width, height=height,
                    prompt=prompt, response=text, thermal_rgb_sha256=thermal_hash, **score))
                n += 1; c50 += iou >= .5; c70 += iou >= .7; invalid += pred is None; iou_sum += iou
                if n % 20 == 0 or n == len(records):
                    print(f'{dataset}/{split} {n}/{len(records)} Acc50={100*c50/n:.2f} Acc70={100*c70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-start:.1f}s', flush=True)
        metrics.setdefault(dataset, {})[split] = dict(n=n, full_split_n=full_n, complete=n == full_n,
            correct50=c50, correct70=c70, invalid=invalid, acc50=c50/max(n,1), acc70=c70/max(n,1),
            mean_iou=iou_sum/max(n,1), prediction_file=str(pred_file), annotation_sha256=annotations[f'{dataset}/{split}'])
        atomic_json(metrics_file, metrics)
    print(json.dumps(metrics, indent=2), flush=True)

if __name__ == '__main__': main()
