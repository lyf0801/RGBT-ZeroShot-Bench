#!/usr/bin/env python3
"""Single-process GLIP-L RGB-T, preserving current single-modal REC policy."""
import argparse, fcntl, hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'adapters/glip'
sys.path[:0] = [str(SOURCE), str(ROOT / 'scripts'), str(ROOT)]
import evaluate_glip_l_thermal_zenith as native_t
from glip_l_rgbt_runtime_zenith import SharedFPNRawSum
from mmcv.transforms import BaseTransform
from mmdet.registry import MODELS, TRANSFORMS
from mmdet.utils import register_all_modules
from mmengine.dataset import Compose
from rexseek_resume import atomic_json, read_rows, append_row
import eval_glip_zeroshot as native
import rgbt_glip.zeroshot  # Explicitly register the existing ZeroShotGLIP class.
from rgbt_glip.data import annotation_path, parse_groundbench_record
from rgbt_glip.metric import RGBTGroundingMetric, groundbench_iou
from glip_pipeline import pipeline

HOME = Path(os.environ.get('ZENITH_HOME', str(ROOT.parents[1])))
DATA = HOME / 'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
sha = native_t.sha
resolve = native_t.resolve
pixels = native_t.pixels


@TRANSFORMS.register_module()
class LoadGLIPRawPairZenith(BaseTransform):
    def transform(self, result):
        with Image.open(resolve(result['img_path'])) as image:
            rgb = np.asarray(image.convert('RGB'))
        thermal, _ = pixels(result['img_path2'])
        if rgb.shape != thermal.shape or rgb.shape[:2] != (result['height'], result['width']):
            raise ValueError('RGB/T/annotation geometry mismatch')
        # Native detection preprocessing expects BGR, then repeated thermal.
        result['img'] = np.ascontiguousarray(np.concatenate([rgb[..., ::-1], thermal], axis=2))
        result.update(img_shape=rgb.shape[:2], ori_shape=rgb.shape[:2],
                      scale_factor=(1., 1.), flip=False, flip_direction=None)
        return result


def make_item(rec, index, data_root, transform):
    base = data_root / 'image_data/rgbtvg/rgbtvg-images/all'
    return transform(parse_groundbench_record(rec, index, base / 'rgb', base / 'ir'))


def make_transform():
    steps = pipeline(800, 1333, False)
    steps[0] = dict(type='LoadGLIPRawPairZenith')
    return Compose(steps)


def model_config():
    return native.make_config(argparse.Namespace(short_edge=800, max_edge=1333,
        batch_size=1, log_interval=20, workers=0, model_size='l',
        bert_path=ROOT/'checkpoints/bert-base-uncased'))


def validate_row(row, rec, index):
    x, y, w, h = map(int, rec[2])
    if (row.get('index'), row.get('filename'), row.get('caption'), row.get('gt_xyxy'),
        row.get('input_modality'), row.get('fusion')) != (index, rec[0], str(rec[3]),
        [x, y, x+w, y+h], 'RGB+T', 'A+B'):
        raise ValueError('Resume sample identity mismatch: ' + str(index))
    box = row['pred_xyxy']
    if box is not None:
        if len(box) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in box):
            raise ValueError('Invalid cached box')
        if not (0 <= box[0] <= box[2] <= rec[1]['width'] and
                0 <= box[1] <= box[3] <= rec[1]['height']):
            raise ValueError('Cached box outside native clipped extent')
    iou = groundbench_iou(box, row['gt_xyxy']) if box is not None else 0.
    if not math.isfinite(row['iou']) or abs(iou-row['iou']) > 1e-8:
        raise ValueError('Cached IoU mismatch')


def summary(rows, total):
    n = len(rows)
    return dict(n=n, full_split_n=total, complete=n == total,
        correct50=sum(r['iou'] >= .5 for r in rows),
        correct70=sum(r['iou'] >= .7 for r in rows),
        invalid=sum(r['pred_xyxy'] is None for r in rows),
        acc50=sum(r['iou'] >= .5 for r in rows)/max(n, 1),
        acc70=sum(r['iou'] >= .7 for r in rows)/max(n, 1),
        mean_iou=sum(r['iou'] for r in rows)/max(n, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--datasets', nargs='+', choices=['flir', 'm3fd', 'mfad'], default=['flir', 'm3fd', 'mfad'])
    parser.add_argument('--splits', nargs='+', choices=['train','val','test','testA','testB','testC'], default=['train','val','test','testA','testB','testC'])
    parser.add_argument('--limit', type=int)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--data-root', type=Path, default=DATA)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('Positive limit required')
    for name in ['custom_official_rgb', 'custom_official_t']:
        protected = (ROOT/'runs'/name).resolve()
        if args.output.resolve() == protected or protected in args.output.resolve().parents:
            parser.error('Single-modal outputs protected')
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output/'.evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    register_all_modules(init_default_scope=True)
    plans, annotations, pairs = [], {}, {}
    for ds in args.datasets:
        for split in args.splits:
            ann = annotation_path(str(args.data_root), ds, split)
            records = torch.load(ann, map_location='cpu', weights_only=False)
            total = len(records)
            records = records[:args.limit] if args.limit else records
            for index, rec in enumerate(records):
                base = args.data_root/'image_data/rgbtvg/rgbtvg-images/all'
                parse_groundbench_record(rec, index, base/'rgb', base/'ir')
                pairs[str(rec[0])] = (resolve(base/'rgb'/rec[0]), resolve(base/'ir'/rec[0]), rec[1])
            annotations[ds+'/'+split] = sha(ann)
            plans.append((ds, split, records, total))
    modes = {}
    for rgb, thermal, size in pairs.values():
        with Image.open(rgb) as r, Image.open(thermal) as t:
            if r.size != t.size or r.size != (size['width'], size['height']):
                raise ValueError('Paired image header geometry mismatch')
            if t.mode not in ('L', 'RGB', 'RGBA'):
                raise ValueError('Unsupported stored thermal pixels')
            modes[t.mode] = modes.get(t.mode, 0)+1
    preflight = dict(splits=len(plans), expressions=sum(len(p[2]) for p in plans),
        unique_images=len(pairs), headers_verified=True, thermal_storage_modes=modes)
    atomic_json(args.output/'paired_preflight.json', preflight)
    print(f"Preflight passed: {len(plans)} splits, {preflight['expressions']} expressions, {len(pairs)} paired images", flush=True)
    if args.check_only:
        return
    checkpoint = ROOT/'checkpoints'/native.WEIGHTS['l'][0]
    digest = native.checked_checkpoint(checkpoint, 'l')
    cfg = model_config()
    sources = [Path(__file__), ROOT/'scripts/glip_l_rgbt_runtime_zenith.py',
        ROOT/'scripts/custom_tasks/glip_l_rgbt_zenith.sh', ROOT/'scripts/rexseek_resume.py',
        ROOT/'scripts/evaluate_glip_l_thermal_zenith.py', SOURCE/'eval_glip_zeroshot.py',
        SOURCE/'glip_pipeline.py', SOURCE/'configs/rgbt_glip_l.py',
        *sorted((SOURCE/'rgbt_glip').glob('*.py')),
        Path(__import__('mmdet').__file__).parent/'models/detectors/glip.py', Path(__import__('mmdet').__file__).parent/'models/dense_heads/atss_vlfusion_head.py']
    protocol = dict(version=1, model='GLIP-L', input_modality='RGB+T', fusion='A+B',
        feature_location='same frozen Swin-L/FPN twice, raw five-level sum before native VL fusion',
        copied_ir_modules='native wrapper instantiated for strict loading; never used by RGB-T',
        precision='FP32', resize='native paired Pillow short800 max1333; normalization and padding unchanged',
        thermal='stored uint8 first channel repeated3', text='unchanged whole-expression project REC spans, native right-prefix256 and native punctuation policy',
        selection='native score argmax then original extent clipping; no GT choice',
        metric='native float64 continuous IoU>=.5/.7', scope='OpenMMLab official backend + retained project REC + project RGB-T, not Microsoft-native REC equivalence',
        checkpoint_sha256=digest, config=cfg.to_dict(),
        bert_assets={str(p):sha(p) for p in sorted((ROOT/'checkpoints/bert-base-uncased').glob('*')) if p.is_file()},
        source_sha256={str(p):sha(p) for p in sources}, annotations=annotations,
        datasets=args.datasets, splits=args.splits, limit=args.limit, seed=42,
        single_process=True, data_root=str(args.data_root.resolve()))
    protocol = json.loads(json.dumps(protocol))
    pp = args.output/'protocol.json'
    if pp.exists():
        if json.loads(pp.read_text()) != protocol:
            raise ValueError('Protocol mismatch; results cannot be reused')
    else:
        if list(args.output.rglob('*_predictions.jsonl')):
            raise ValueError('Predictions without provenance protocol')
        atomic_json(pp, protocol)
    model, fusion, metrics = None, None, {}
    transform = make_transform()
    metric = RGBTGroundingMetric()
    for ds, split, records, total in plans:
        dest = args.output/('rgbtvg_'+ds)/(split+'_predictions.jsonl')
        dest.parent.mkdir(exist_ok=True)
        rows = read_rows(dest, repair_tail=True)
        if len(rows) > len(records):
            raise ValueError('Too many cached rows: '+str(dest))
        for i, row in enumerate(rows):
            validate_row(row, records[i], i)
        print(f'rgbtvg_{ds}/{split}: resuming {len(rows)}/{len(records)}', flush=True)
        if len(rows) < len(records) and model is None:
            torch.cuda.set_device(torch.device(args.device))
            model = MODELS.build(cfg.model)
            loaded = model.load_rgbt_checkpoint(checkpoint, write_audit=False)
            if loaded['source_kind'] != 'single_rgb_glip':
                raise ValueError('Requires original pretrained GLIP')
            model.requires_grad_(False).eval().to(args.device)
            fusion = SharedFPNRawSum(model).install()
            atomic_json(args.output/'checkpoint_audit.json', loaded)
            atomic_json(args.output/'parameter_counts.json', native.parameter_counts(model))
            atomic_json(args.output/'runtime.json', dict(python=sys.executable, torch=torch.__version__,
                current_device=torch.cuda.current_device(), precision='FP32', fusion='A+B',
                actual_gpu_count=1, distributed=False, visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES')))
            print('GLIP-L RGB-T loaded: shared frozen FP32 Swin-L/FPN raw A+B; native BERT/VL head once', flush=True)
        start = time.perf_counter()
        if len(rows) < len(records):
            model.text_audit_path = str(dest.parent/(split+'_text_truncation.jsonl'))
            model._text_truncation_seen.clear()
            with dest.open('a', encoding='utf-8') as stream, torch.inference_mode():
                for i in range(len(rows), len(records)):
                    rec = records[i]
                    item = make_item(rec, i, args.data_root, transform)
                    batch = {key:[value] for key,value in item.items()}
                    before = fusion.consumer_checks
                    outputs = model.test_step(batch)
                    if fusion.consumer_checks != before+1:
                        raise RuntimeError('Expected exactly one native VL consumer call')
                    metric.process(batch, outputs)
                    result = metric.results.pop()
                    rgb_path, ir_path, size = pairs[str(rec[0])]
                    thermal, mode = pixels(ir_path)
                    with Image.open(rgb_path) as im:
                        rgb = np.asarray(im.convert('RGB'))
                    row = dict(index=i, filename=rec[0], caption=str(rec[3]), width=rgb.shape[1], height=rgb.shape[0],
                        gt_xyxy=result['bbox_gt'], pred_xyxy=result['bbox_pred'], score=result['score'], iou=result['iou'],
                        input_modality='RGB+T', fusion='A+B', thermal_mode=mode,
                        rgb_pixels_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                        thermal_pixels_sha256=hashlib.sha256(thermal.tobytes()).hexdigest())
                    validate_row(row, rec, i)
                    append_row(stream, row)
                    rows.append(row)
                    if len(rows)%20 == 0 or len(rows) == 1 or len(rows) == len(records):
                        s = summary(rows, total)
                        print(f'rgbtvg_{ds}/{split} {len(rows)}/{len(records)} Acc50={100*s["acc50"]:.2f} Acc70={100*s["acc70"]:.2f} invalid={s["invalid"]} elapsed={time.perf_counter()-start:.1f}s', flush=True)
        score = summary(rows, total)
        score['prediction_file'] = str(dest)
        metrics.setdefault('rgbtvg_'+ds, {})[split] = score
        atomic_json(args.output/'metrics.json', metrics)
    atomic_json(args.output/'complete.json', dict(selected_complete=True,
        complete=all(v['complete'] for splits in metrics.values() for v in splits.values()),
        records=sum(v['n'] for splits in metrics.values() for v in splits.values()),
        actual_gpu_count=1, single_process=True, protocol_sha256=sha(pp)))
    print('GLIP-L RGB-T selected splits complete', flush=True)


if __name__ == '__main__':
    main()
