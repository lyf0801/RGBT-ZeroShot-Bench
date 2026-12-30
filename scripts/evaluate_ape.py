#!/usr/bin/env python3
"""APE-L_D official RGB visual-grounding evaluation with resumable JSONL output."""
import argparse, fcntl, hashlib, json, os, sys, time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
APE_ROOT = ROOT / "vendor" / "APE"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(APE_ROOT))
DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
IMAGE_ROOT = DATA / 'image_data/rgbtvg/rgbtvg-images/all/rgb'
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
from datasets.rgbt_grounding import split_path
from rexseek_resume import append_row, atomic_json, read_rows, validate_prefix
from verify_mllm_zero_shot import box_iou_float32

CONFIG = APE_ROOT / 'configs/LVISCOCOCOCOSTUFF_O365_OID_VGR_SA1B_REFCOCO_GQA_PhraseCut_Flickr30k/ape_deta/ape_deta_vitl_eva02_clip_vlf_lsj1024_cp_16x4_1080k.py'
WEIGHT = ROOT / 'checkpoints/ape/ape_l_d_model_final.pth'

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()

def gt(row):
    x, y, w, h = map(float, row[2]); return [x, y, x + w, y + h]

def summarize(rows):
    n = len(rows); c50 = sum(r['iou'] >= .5 for r in rows); c70 = sum(r['iou'] >= .7 for r in rows)
    return {'n': n, 'correct50': c50, 'correct70': c70, 'acc50': c50 / max(n, 1), 'acc70': c70 / max(n, 1), 'invalid': sum(r['pred_xyxy'] is None for r in rows)}

def equivalent_config_reference(saved, current):
    """Compare paths to the same APE configuration across workspace locations."""
    old_root = Path('.')
    recorded = Path(saved)
    if recorded.is_relative_to(old_root):
        recorded = ROOT / recorded.relative_to(old_root)
    return recorded.resolve() == Path(current).resolve()

def resolve_image(path):
    """Resolve relocated dataset symlinks without modifying them."""
    if path.is_file(): return path
    if path.is_symlink():
        target = os.readlink(path)
        prefix = '../../'
        if target.startswith(prefix):
            relocated = ROOT.parents[1] / target[len(prefix):]
            if relocated.is_file(): return relocated
    raise FileNotFoundError(path)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', type=Path, default=WEIGHT); p.add_argument('--config', type=Path, default=CONFIG)
    p.add_argument('--output', type=Path, required=True); p.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    p.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS)); p.add_argument('--limit', type=int)
    p.add_argument('--device', default='cuda:0'); p.add_argument('--log-interval', type=int, default=20); p.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    if not a.model.is_file(): raise FileNotFoundError(f'Missing APE checkpoint: {a.model}')
    manifest = {'method': 'APE-L_D (official APE visual-language grounding)', 'model': str(a.model.resolve()), 'model_sha256': sha256(a.model), 'config': str(a.config.resolve()), 'config_sha256': sha256(a.config), 'precision': 'FP32; benchmark configuration, not author eval-only FP16', 'input': 'official APE LazyConfig mapper; dynamic long-side 1024', 'prediction': 'official APE text-prompt inference; highest-score predicted box', 'datasets': a.datasets, 'splits': a.splits, 'limit': a.limit}
    a.output.mkdir(parents=True, exist_ok=True); mp = a.output / 'protocol.json'
    lock = (a.output / '.evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if mp.exists():
        old = json.loads(mp.read_text())
        for k in ('method', 'model_sha256', 'config', 'datasets', 'splits', 'limit'):
            if k == 'config' and equivalent_config_reference(old[k], manifest[k]): continue
            if old.get(k) != manifest[k]: raise ValueError(f'Protocol mismatch: {k}')
        if old.get('config_sha256', manifest['config_sha256']) != manifest['config_sha256']:
            raise ValueError('Protocol mismatch: config_sha256')
        if old.get('precision', manifest['precision']) != manifest['precision']:
            raise ValueError('Protocol mismatch: precision')
    else: atomic_json(mp, manifest)
    plans = []
    for ds in a.datasets:
        for sp in a.splits:
            recs = torch.load(split_path(DATA / 'ref_data_shuffled', ds, sp), map_location='cpu', weights_only=False)
            if a.limit is not None: recs = recs[:a.limit]
            exp = [{'index': i, 'filename': str(r[0]), 'caption': str(r[3]).replace('\n', ' ').strip(), 'gt_xyxy': gt(r)} for i, r in enumerate(recs)]
            path = a.output / ds / f'{sp}_predictions.jsonl'; tmp = path.with_suffix('.jsonl.tmp'); saved = path if path.exists() else tmp
            rows = read_rows(saved, repair_tail=saved == tmp); validate_prefix(rows, exp, ('index', 'filename', 'caption', 'gt_xyxy'), saved)
            plans.append((ds, sp, recs, exp, path, tmp, rows))
    for _, _, recs, _, _, _, _ in plans:
        for rec in recs: resolve_image(IMAGE_ROOT / rec[0])
    print(f'Preflight passed: {len(plans)} splits, {sum(len(x[2]) for x in plans)} records', flush=True)
    if a.check_only: return
    import cv2
    from detectron2.config import LazyConfig
    from ape.engine.defaults import DefaultPredictor
    cfg = LazyConfig.load(str(a.config))
    cfg.train.init_checkpoint = str(a.model.resolve())
    cfg.train.device = a.device
    # The official APE checkpoint contains the EVA-CLIP language weights.  The
    # upstream config's cache_dir points to a training-machine path; disabling
    # that auxiliary preload avoids an unintended network download and lets
    # DetectionCheckpointer restore the bundled weights below.
    if 'model_language' in cfg.model:
        cfg.model.model_language.cache_dir = None
        # Benchmark FP32 configuration. This differs from
        # author train_net.py --eval-only, which casts the complete model FP16.
        cfg.model.model_language.dtype = 'float32'
    cfg.model.model_vision.test_score_thresh = 0.0
    predictor = None
    metrics = {}
    for ds, sp, recs, exp, path, tmp, rows in plans:
        if len(rows) == len(recs): metrics.setdefault(ds, {})[sp] = summarize(rows); continue
        if predictor is None:
            predictor = DefaultPredictor(cfg)
            floating = {str(value.dtype) for value in predictor.model.parameters() if value.is_floating_point()}
            if floating != {'torch.float32'}: raise ValueError(f'Expected FP32 model parameters, got {floating}')
            atomic_json(a.output / 'runtime.json', {'precision': 'FP32', 'parameter_dtypes': sorted(floating), 'language_dtype': 'float32', 'score_threshold': 0.0, 'device': a.device, 'python': sys.executable, 'torch': torch.__version__})
            print('APE historical FP32 configuration loaded; native DefaultPredictor, top-score single box', flush=True)
        path.parent.mkdir(parents=True, exist_ok=True); c50 = sum(r['iou'] >= .5 for r in rows); c70 = sum(r['iou'] >= .7 for r in rows); invalid = sum(r['pred_xyxy'] is None for r in rows); start = len(rows); t0 = time.time()
        with tmp.open('a', encoding='utf8') as f:
            for i, rec in enumerate(recs[start:], start):
                image_path = resolve_image(IMAGE_ROOT / rec[0]); image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if image is None: raise ValueError(f'Cannot decode original RGB image: {image_path}')
                pred = None; score = None
                if image is not None:
                    with torch.inference_mode(): out = predictor(image, str(rec[3]).replace('\n', ' ').strip())
                    inst = out.get('instances');
                    if inst is not None and len(inst) > 0:
                        j = int(inst.scores.argmax()); pred = [float(x) for x in inst.pred_boxes.tensor[j].cpu()]; score = float(inst.scores[j].cpu())
                iou = box_iou_float32(pred, exp[i]['gt_xyxy']) if pred else 0.0
                append_row(f, dict(exp[i], pred_xyxy=pred, score=score, iou=iou)); c50 += iou >= .5; c70 += iou >= .7; invalid += pred is None
                if (i + 1) % a.log_interval == 0 or i + 1 == len(recs): print(f'{ds}/{sp} {i+1}/{len(recs)} Acc50={100*c50/(i+1):.2f} Acc70={100*c70/(i+1):.2f} invalid={invalid} elapsed={time.time()-t0:.1f}s', flush=True)
        tmp.replace(path); metrics.setdefault(ds, {})[sp] = summarize(read_rows(path)); atomic_json(a.output / 'metrics.json', metrics)
    atomic_json(a.output / 'metrics.json', metrics); print(f'Completed: {a.output}', flush=True)

if __name__ == '__main__': main()
