#!/usr/bin/env python3
"""Official LLaVA-Grounding REC inference on RGB-T GroundBench (thermal only)."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from PIL import Image
from datasets.rgbt_grounding import split_path
from rexseek_resume import append_row, atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parents[1] / "RGBTGrounding/dataset_and_pretrain_model/datasets/VG"
from llava_grounding_thermal_pixels_zenith import resolve_image, thermal_png
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
SOURCE_COMMIT = '668b7cc3d536ee721d09d04eeff56f8221d72e62'
WEIGHT_REVISION = '46a8a3859b436b98a0d39330b083fcfa36de279a'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def ground_truth(rec):
    x, y, w, h = map(int, rec[2])
    return [x, y, x + w, y + h]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=ROOT / 'checkpoints/llava-grounding-v0-7b')
    p.add_argument('--clip-model', type=Path, default=ROOT / 'checkpoints/clip-vit-large-patch14')
    p.add_argument('--data-root', type=Path, default=DATA / 'image_data')
    p.add_argument('--split-root', type=Path, default=DATA / 'ref_data_shuffled')
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    p.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    if a.limit is not None and a.limit <= 0:
        p.error('--limit must be positive')
    a.output = a.output.resolve()
    if a.output.is_relative_to((ROOT/'runs/custom_official_rgb').resolve()):p.error('RGB output protected')
    if a.output.exists() and any(a.output.iterdir()) and not a.resume:
        raise FileExistsError(f'Output exists: {a.output}; use --resume')

    source = ROOT / 'vendor/LLaVA-Grounding'
    source_commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    if source_commit != SOURCE_COMMIT:
        raise ValueError(f'Unexpected LLaVA-Grounding source revision: {source_commit}')
    for file in ('config.json', 'pytorch_model-00001-of-00002.bin', 'pytorch_model-00002-of-00002.bin',
                 'pytorch_model.bin.index.json', 'tokenizer.model'):
        if not (a.model / file).is_file():
            raise FileNotFoundError(a.model / file)
    for file in ('config.json', 'pytorch_model.bin', 'preprocessor_config.json'):
        if not (a.clip_model / file).is_file():
            raise FileNotFoundError(a.clip_model / file)

    plans, annotations = [], {}
    for dataset in a.datasets:
        for split in a.splits:
            ann = split_path(a.split_root, dataset, split)
            records = torch.load(ann, map_location='cpu', weights_only=False)
            total = len(records)
            if a.limit:
                records = records[:a.limit]
            for rec in records:
                image = resolve_image(a.data_root, rec[0])
                if not image.is_file():
                    raise FileNotFoundError(image)
                if not str(rec[3]).strip():
                    raise ValueError(f'Empty expression in {ann}')
            annotations[f'{dataset}/{split}'] = sha256(ann)
            plans.append((dataset, split, records, total))
    print(f'Preflight passed: {len(plans)} splits, {sum(len(x[2]) for x in plans)} records', flush=True)
    if a.check_only:
        return

    a.output.mkdir(parents=True, exist_ok=True)
    lock = (a.output / '.evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = dict(
        model='LLaVA-Grounding v0 7B + official 0.3B grounding module',
        source_commit=source_commit, weight_repo='Haozhangcx/llava_grounding_gd_vp',
        weight_revision=WEIGHT_REVISION,
        model_shards={name: sha256(a.model / name) for name in ('pytorch_model-00001-of-00002.bin', 'pytorch_model-00002-of-00002.bin')},
        clip_checkpoint_sha256=sha256(a.clip_model / 'pytorch_model.bin'),
        official_config='configs/openseed/openseed_swint_lang_joint_2st_visual_prompt.yaml',
        input_modality='T only; uint8 first channel repeated3 lossless original-size PNG', evaluator_sha256=sha256(Path(__file__)), thermal_pixels_runtime_sha256=sha256(ROOT/'scripts/llava_grounding_thermal_pixels_zenith.py'), preprocessing='official Flickr mapper: CLIP-L/14 processor and 1024-square ResizeScale+FixedSizeCrop',
        prompt='official REC format: {expression} (with grounding)', box_policy='official predicted_boxes[0], direct box head; no mask-to-box',
        precision='FP16 (official loader)', transformers_version=__import__('transformers').__version__,
        load_compatibility='drop only deterministic rotary_emb.inv_freq buffers absent in Transformers 4.34, then strict-load every other key',
        invalid_policy='count as miss; no resampling',
        iou='project float32 continuous xyxy; >=0.5 and >=0.7', limit=a.limit,
        data_root=str(a.data_root.resolve()), annotations=annotations)
    verified=json.loads((a.model/'integrity_verified.json').read_text())
    if verified['revision']!=WEIGHT_REVISION or manifest['model_shards']!={k:v for k,v in verified['sha256'].items() if k in manifest['model_shards']}:raise ValueError('Official checkpoint SHA mismatch')
    protocol = a.output / 'protocol.json'
    if protocol.exists():
        old = json.loads(protocol.read_text())
        for key, value in manifest.items():
            if old.get(key) != value:
                raise ValueError(f'Protocol mismatch: {key}; use a fresh output directory')
    else:
        atomic_json(protocol, manifest)

    pending = any(len(read_rows(a.output / dataset / f'{split}_predictions.jsonl', repair_tail=True)) < len(records) for dataset,split,records,_ in plans)
    if pending:
        os.environ.setdefault('TORCH_HOME', str(ROOT / 'checkpoints/llava-grounding-torch'))
        sys.path.insert(0, str(source))
        sys.path.insert(0, str(source / 'llava/model/openseed/body/encoder/ops'))
        from transformers import CLIPImageProcessor, CLIPVisionModel
        from llava.model.multimodal_encoder.clip_encoder import CLIPVisionTower

        # The upstream implementation hard-codes an unavailable developer cache path.
        # Keep its architecture and weights, redirect only the CLIP assets to the
        # identical locally verified OpenAI CLIP-L/14 checkpoint.
        def load_local_clip(self):
            self.image_processor = CLIPImageProcessor.from_pretrained(str(a.clip_model))
            self.vision_tower = CLIPVisionModel.from_pretrained(str(a.clip_model))
            self.vision_tower.requires_grad_(False)
            self.is_loaded = True
        CLIPVisionTower.load_model = load_local_clip
        original_clip_init = CLIPVisionTower.__init__
        def init_local_clip(self, vision_tower, args, delay_load=False):
            return original_clip_init(self, str(a.clip_model), args, delay_load=delay_load)
        CLIPVisionTower.__init__ = init_local_clip


        from llava.eval.LLaVA_G_Eval import Evaluator_MM, Evaluator_MM_Inter
        from llava import conversation as conversation_lib
        from llava.mm_utils import tokenizer_image_token

        # Transformers 4.34 makes rotary inverse-frequency buffers non-persistent,
        # while the released 4.31-era checkpoint stores them. They are deterministic
        # from the model config. Filter only these buffers; retain strict validation
        # for every trained parameter and for the OpenSeeD grounding modules.
        def load_parameters_compat(self, model_path):
            loaded = {}
            for filename in os.listdir(model_path):
                if filename.endswith('.bin') and filename.startswith('pytorch_model'):
                    loaded.update(torch.load(os.path.join(model_path, filename), map_location='cpu'))
            rotary = [key for key in loaded if key.endswith('.rotary_emb.inv_freq')]
            if rotary and len(rotary) != 32:
                raise ValueError(f'Unexpected rotary buffer count: {len(rotary)}')
            for key in rotary:
                del loaded[key]
            print(f'Loading checkpoint strictly; omitted {len(rotary)} deterministic rotary buffers', flush=True)
            self.model.load_state_dict(loaded, strict=True)
        Evaluator_MM.load_parameters = load_parameters_compat

        def preprocess_official_demo(sources, tokenizer, has_image=False):
            # Exact one-turn version of LLaVA-Grounding's public Gradio demo
            # preprocess_multi_conv: retain prompt tokens as labels, append the
            # assistant prefix, and let its autoregressive routine emit <seg>.
            conv = conversation_lib.default_conversation.copy()
            roles = {'human': conv.roles[0], 'gpt': conv.roles[1]}
            conv.messages = []
            for source in sources:
                for sentence in source:
                    conv.append_message(roles[sentence['from']], sentence['value'])
            prompt = conv.get_prompt()
            prompt = 'ASSISTANT: '.join(prompt.split('ASSISTANT: ')[:-1]) + 'ASSISTANT:'
            prompt = prompt.replace('</s>', '')
            if has_image:
                input_ids = tokenizer_image_token(prompt, tokenizer, return_tensors='pt').unsqueeze(0)
            else:
                input_ids = tokenizer(prompt, return_tensors='pt').input_ids
            return {'input_ids': input_ids, 'labels': input_ids.clone()}
        vision_cfg = source / 'configs/openseed/openseed_swint_lang_joint_2st_visual_prompt.yaml'
        inter_cfg = source / 'configs/semsam/visual_prompt_encoder.yaml'
        # Both Swin backbones are fully restored by load_parameters(strict=True)
        # AFTER construction. Downloading ImageNet initialization here is redundant
        # and hangs on fresh worker caches. Override initialization flags in memory,
        # preserving vendor configs and every trained checkpoint parameter.
        from detectron2.config import LazyConfig
        import socket
        original_config_load = LazyConfig.load
        original_connect = socket.socket.connect
        initialization_configs = {vision_cfg.resolve(), inter_cfg.resolve()}

        def load_offline_config(filename, *args, **kwargs):
            cfg = original_config_load(filename, *args, **kwargs)
            if Path(filename).resolve() in initialization_configs:
                cfg.MODEL.BACKBONE.LOAD_PRETRAINED = False
                print(f'Offline initialization: skip redundant Swin pretraining for {Path(filename).name}', flush=True)
            return cfg

        def refuse_network(sock, address):
            raise RuntimeError(f'Unexpected network access during offline model initialization: {address}; prepare required assets locally')

        LazyConfig.load = staticmethod(load_offline_config)
        socket.socket.connect = refuse_network
        try:
            backend = Evaluator_MM_Inter(str(a.model.resolve()), str(vision_cfg), str(inter_cfg))
        finally:
            LazyConfig.load = staticmethod(original_config_load)
            socket.socket.connect = original_connect
        print('Offline initialization and strict checkpoint restoration complete', flush=True)
        backend.data_mapper.preprocess = preprocess_official_demo
        model_device = next(backend.model.parameters()).device

    metrics_file = a.output / 'metrics.json'
    metrics = json.loads(metrics_file.read_text()) if metrics_file.exists() else {}
    for dataset, split, records, full_n in plans:
        prediction_file = a.output / dataset / f'{split}_predictions.jsonl'
        prediction_file.parent.mkdir(parents=True, exist_ok=True)
        rows = read_rows(prediction_file, repair_tail=True)
        if len(rows) > len(records):
            raise ValueError(f'Too many cached rows: {prediction_file}')
        c50 = c70 = invalid = 0
        iou_sum = 0.0
        for index, row in enumerate(rows):
            rec = records[index]
            if row.get('modality')!='T':raise ValueError('Non-thermal cache')
            gt = ground_truth(rec)
            if (row.get('index'), row.get('filename'), row.get('caption'), row.get('gt_xyxy')) != (index, rec[0], str(rec[3]), gt):
                raise ValueError(f'Resume sample mismatch: {prediction_file}:{index}')
            pred = row.get('pred_xyxy')
            iou = box_iou_float32(pred, gt) if pred is not None else 0.0
            if abs(iou - row['iou']) > 1e-5:
                raise ValueError(f'Resume IoU mismatch: {prediction_file}:{index}')
            c50 += int(iou >= .5); c70 += int(iou >= .7); invalid += int(pred is None); iou_sum += iou
        n = len(rows)
        started = time.perf_counter()
        print(f'{dataset}/{split}: resuming {n}/{len(records)}', flush=True)
        with prediction_file.open('a', encoding='utf-8') as out:
            for index in range(n, len(records)):
                rec = records[index]
                image_path, pixels_sha = thermal_png(resolve_image(a.data_root, rec[0]))
                with Image.open(image_path) as im:
                    width, height = im.size
                prompt = f'{str(rec[3]).strip()} (with grounding)'
                conversation = [{'from': 'human', 'value': '<image> ' + prompt},
                                {'from': 'gpt', 'value': 'Placeholder.'}]
                item = dict(file_name=str(image_path), image_id=index, question_id=index,
                            width=width, height=height, conversations=[[conversation, None]], points=None)
                mapped = backend.data_mapper(item)[0]
                for key, value in mapped.items():
                    if isinstance(value, torch.Tensor):
                        mapped[key] = value.to(model_device)
                with torch.inference_mode():
                    response_text, boxes, _, _ = backend.evaluate_sample([mapped])
                pred = None
                if boxes and boxes[0] is not None and len(boxes[0]):
                    # OpenSeeD predicts normalized boxes in the square Flickr
                    # canvas. The public demo reverses its letterbox by dividing
                    # the short-axis coordinates by min(W,H)/max(W,H).
                    box = boxes[0][0].detach().float().cpu().reshape(-1).tolist()
                    ratio = min(width, height) / max(width, height)
                    if width > height:
                        box[1] /= ratio; box[3] /= ratio
                    elif height > width:
                        box[0] /= ratio; box[2] /= ratio
                    box = [box[0] * width, box[1] * height, box[2] * width, box[3] * height]
                    if all(torch.isfinite(torch.tensor(box)).tolist()) and box[2] > box[0] and box[3] > box[1]:
                        pred = box
                gt = ground_truth(rec)
                iou = box_iou_float32(pred, gt) if pred is not None else 0.0
                append_row(out, dict(index=index, filename=rec[0], caption=str(rec[3]), width=width,
                                     height=height, modality='T', thermal_pixels_sha256=pixels_sha, prompt=prompt, response=response_text,
                                     pred_xyxy=pred, gt_xyxy=gt, iou=iou))
                n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7); invalid += int(pred is None); iou_sum += iou
                if n % 20 == 0 or n == len(records):
                    elapsed = time.perf_counter() - started
                    print(f'{dataset}/{split} {n}/{len(records)} Acc50={100*c50/n:.2f} Acc70={100*c70/n:.2f} invalid={invalid} elapsed={elapsed:.1f}s', flush=True)
        metrics.setdefault(dataset, {})[split] = dict(n=n, full_split_n=full_n, complete=n == full_n,
            correct50=c50, correct70=c70, invalid=invalid, acc50=c50 / max(n, 1),
            acc70=c70 / max(n, 1), mean_iou=iou_sum / max(n, 1),
            prediction_file=str(prediction_file), annotation_sha256=annotations[f'{dataset}/{split}'])
        atomic_json(metrics_file, metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
