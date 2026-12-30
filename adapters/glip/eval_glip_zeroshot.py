#!/usr/bin/env python3
"""Zero-shot REC with original GLIP weights: RGB, thermal, or FPN mean.

No optimizer, parameter updates, training loader, checkpoint selection, or
ground-truth-based proposal selection. Existing trained-model evaluation and
all Large training files are left unchanged.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from mmengine.config import Config
from mmengine.dataset import pseudo_collate
from mmdet.registry import DATASETS, MODELS
from mmdet.utils import register_all_modules

ROOT = Path(__file__).resolve().parent
WEIGHTS = {
    't': ('glip_tiny_mmdet-c24ce662.pth',
          'c24ce662382143810330c06f553f59ba40096b6b0fa22cf1c8922dd0d743a16e'),
    'l': ('glip_l_mmdet-abfe026b.pth',
          'abfe026be11572201e09ca4b9fb64d4cdeedcd98367202c64ce508d5c559fa96'),
}
MAIN_SPLITS = ('val', 'test', 'testA', 'testB', 'testC')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-size', choices=['t', 'l'], default='t')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--datasets', choices=['flir', 'm3fd', 'mfad'], nargs='+',
                   default=['flir', 'm3fd', 'mfad'])
    p.add_argument('--input-modes', choices=['rgb', 't', 'rgbt'], nargs='+',
                   default=['rgb', 't', 'rgbt'])
    p.add_argument('--splits', choices=MAIN_SPLITS, nargs='+', default=list(MAIN_SPLITS))
    p.add_argument('--all-attributes', action='store_true')
    p.add_argument('--data-root', type=Path, default=ROOT.parents[2] /
                   'dataset_and_pretrain_model/datasets/VG')
    p.add_argument('--bert-path', type=Path, default=ROOT.parents[1] / 'checkpoints/bert-base-uncased')
    p.add_argument('--short-edge', type=int, default=224)
    p.add_argument('--max-edge', type=int, default=224)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--limit', type=int, help='Requests per split for diagnostics')
    p.add_argument('--output', type=Path)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--log-interval', type=int, default=50)
    p.add_argument('--dry-run', action='store_true', help='Validate paths/config only; no model')
    p.add_argument('--audit-only', action='store_true', help='Strict CPU weight/parameter audit')
    return p


def make_config(args):
    if min(args.short_edge, args.max_edge, args.batch_size, args.log_interval) <= 0:
        raise ValueError('Image sizes, batch size and log interval must be positive')
    if args.short_edge > args.max_edge or args.workers < 0:
        raise ValueError('Require short_edge <= max_edge and workers >= 0')
    if args.short_edge == args.max_edge and args.max_edge % 32:
        raise ValueError('Fixed square size must be a multiple of 32')
    cfg = Config.fromfile(str(ROOT / f'configs/rgbt_glip_{args.model_size}.py'))
    cfg.custom_imports = dict(imports=['rgbt_glip', 'rgbt_glip.zeroshot'],
                              allow_failed_imports=False)
    cfg.model.type = 'ZeroShotGLIP'
    cfg.model.pretrained = None
    cfg.model.audit_path = None
    cfg.model.backbone.with_cp = False
    cfg.model.language_model.use_checkpoint = False
    cfg.model.bbox_head.use_checkpoint = False
    cfg.model.language_model.name = str(args.bert_path.resolve())
    cfg.model.bbox_head.lang_model_name = str(args.bert_path.resolve())
    cfg.model.data_preprocessor.pad_to_size = (
        args.max_edge if args.short_edge == args.max_edge else None)
    return cfg


def checked_checkpoint(path, model_size):
    """Prevent a fine-tuned or wrong-size model from masquerading as zero-shot."""
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != WEIGHTS[model_size][1]:
        raise ValueError('Zero-shot requires the verified original GLIP-' + model_size.upper()
                         + ' checkpoint; SHA256 mismatch: ' + str(path))
    return actual


def parameter_counts(model):
    counts = {name: sum(p.numel() for p in child.parameters())
              for name, child in model.named_children()}
    total = sum(p.numel() for p in model.parameters())
    extra = counts['backbone_ir'] + counts['neck_ir']
    return dict(total_instantiated_parameters=total,
                single_visual_path_parameters=total - extra,
                copied_thermal_visual_parameters=extra,
                parameters_by_module=counts,
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))


def write_metrics(output, records):
    (output / 'metrics.json').write_text(json.dumps(records, indent=2) + '\n')
    fields = ['model', 'input_mode', 'dataset', 'split', 'status', 'num_samples',
              'Acc@0.5', 'Acc@0.7', 'mIoU', 'short_edge', 'max_edge', 'source']
    with (output / 'metrics.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def main():
    a = parser().parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    register_all_modules(init_default_scope=True)
    import rgbt_glip.zeroshot  # noqa: F401
    from rgbt_glip.data import ATTRIBUTE_GROUPS, annotation_path
    from rgbt_glip.metric import RGBTGroundingMetric
    from glip_pipeline import pipeline
    cfg = make_config(a)
    checkpoint = (a.checkpoint or ROOT.parents[1] / 'checkpoints' / WEIGHTS[a.model_size][0]).resolve()
    required = [checkpoint] + [a.bert_path / name for name in
                               ('config.json', 'vocab.txt', 'pytorch_model.bin')]
    if not a.audit_only:
        required += [annotation_path(str(a.data_root), ds, sp)
                     for ds in a.datasets for sp in a.splits]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(str(path))
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = a.output or ROOT / 'evaluation_zeroshot' / (
        f'glip_{a.model_size}_s{a.short_edge}_max{a.max_edge}_{run_id}')
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Refusing to overwrite results; use a new --output: ' + str(output))
    output.mkdir(parents=True, exist_ok=True)
    cfg.dump(str(output / 'resolved_config.py'))
    provenance = dict(setting='zero-shot target datasets; no parameter updates',
                      model='GLIP-' + a.model_size.upper(), precision='FP32',
                      checkpoint=str(checkpoint), arguments=vars(a),
                      created_utc=run_id, output=str(output), status='configured',
                      fusion='elementwise mean of matching FPN levels before VL fusion',
                      text_policy='whole expression; right truncate at 256 including special tokens',
                      selection='top model score, no GT-based selection; empty prediction is failure',
                      pretraining_overlap='Not independently audited; do not claim all images unseen')
    metadata = output / 'run.json'
    metadata.write_text(json.dumps(provenance, indent=2, default=str) + '\n')
    print(f'GLIP-{a.model_size.upper()} zero-shot; datasets={a.datasets}; modes={a.input_modes}; '
          f'resize=({a.short_edge}, {a.max_edge}); FP32; output={output}', flush=True)
    if a.dry_run:
        print('Dry run only: no model built, no predictions or metrics.', flush=True)
        return
    provenance['checkpoint_sha256'] = checked_checkpoint(checkpoint, a.model_size)
    model = MODELS.build(cfg.model)
    audit = model.load_rgbt_checkpoint(checkpoint, write_audit=False)
    if audit['source_kind'] != 'single_rgb_glip':
        raise ValueError('A fine-tuned dual-stream checkpoint is not zero-shot')
    model.requires_grad_(False)
    model.eval()
    counts = parameter_counts(model)
    provenance['parameter_counts'] = counts
    (output / 'checkpoint_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    (output / 'parameter_counts.json').write_text(json.dumps(counts, indent=2) + '\n')
    print('Parameter counts: ' + json.dumps(counts), flush=True)
    if a.audit_only:
        provenance['status'] = 'cpu_audit_passed_no_inference'
        metadata.write_text(json.dumps(provenance, indent=2, default=str) + '\n')
        return
    device = torch.device(a.device)
    model.to(device)
    splits = list(a.splits)
    if a.all_attributes:
        splits.extend('test_' + code for codes in ATTRIBUTE_GROUPS.values() for code in codes)
    records = []
    provenance['status'] = 'running'
    metadata.write_text(json.dumps(provenance, indent=2, default=str) + '\n')
    with torch.no_grad():
        for dataset in dict.fromkeys(a.datasets):
            for mode in dict.fromkeys(a.input_modes):
                model.set_input_mode(mode)
                dest = output / dataset / mode
                dest.mkdir(parents=True, exist_ok=True)
                model.text_audit_path = str(dest / 'text_truncation.jsonl')
                model._text_truncation_seen.clear()
                for split in dict.fromkeys(splits):
                    source = annotation_path(str(a.data_root), dataset, split)
                    record = dict(model='GLIP-' + a.model_size.upper(), input_mode=mode,
                                  dataset=dataset, split=split, short_edge=a.short_edge,
                                  max_edge=a.max_edge, source=str(source))
                    if not source.is_file():
                        if split in MAIN_SPLITS:
                            raise FileNotFoundError(str(source))
                        record.update(status='unavailable', num_samples=0)
                    else:
                        ds = DATASETS.build(dict(type='RGBTGroundingDataset',
                            data_root=str(a.data_root.resolve()), dataset=dataset, split=split,
                            test_mode=True, pipeline=pipeline(a.short_edge, a.max_edge, False)))
                        if a.limit is not None:
                            if a.limit <= 0 or output.name in ('full', 'full_aligned'):
                                raise ValueError('Use a positive limit and a separate diagnostic output directory')
                            ds = torch.utils.data.Subset(ds, range(min(len(ds), a.limit)))
                        loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False,
                                            num_workers=a.workers, collate_fn=pseudo_collate)
                        metric = RGBTGroundingMetric(outfile=str(dest / (split + '.jsonl')))
                        for step, batch in enumerate(loader, 1):
                            predictions = model.test_step(batch)
                            metric.process(batch, predictions)
                            if step % a.log_interval == 0 or step == len(loader):
                                print(f'{dataset}/{mode}/{split}: batch {step}/{len(loader)}', flush=True)
                        record.update(status='ok', **metric.evaluate(len(ds)))
                        del ds, loader, metric
                    records.append(record)
                    write_metrics(output, records)
                    print(json.dumps(record), flush=True)
    provenance['status'] = 'completed'
    metadata.write_text(json.dumps(provenance, indent=2, default=str) + '\n')
    print('Completed: ' + str(output / 'metrics.csv'), flush=True)


if __name__ == '__main__':
    main()
