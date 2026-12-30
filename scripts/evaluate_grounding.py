"""Evaluate one saved SAM3 grounding checkpoint without changing training outputs."""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import build_loader, unpack_batch
from models import SAM3RGBTGrounding
from train import aligned_iou


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--splits', nargs='+', default=['val', 'test', 'testA', 'testB', 'testC'])
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--diagnose-queries', action='store_true',
                   help='Save GT-assisted query diagnostics; these are not benchmark scores')
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(2025)
    torch.backends.cuda.matmul.allow_tf32 = torch.cuda.get_device_properties(0).major >= 8
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    saved = torch.load(args.checkpoint, map_location='cpu', mmap=True)
    cfg = saved['args']
    is_v2 = saved.get('version') == 'v2_native_sam3_box'
    model_class = SAM3RGBTGrounding
    loader_builder = build_loader
    loader_options = {}
    if is_v2:
        from models.grounding_v2 import SAM3RGBTGroundingV2
        from data_v2 import build_loader as build_v2_loader
        model_class = SAM3RGBTGroundingV2
        loader_builder = build_v2_loader
        loader_options['preprocessing'] = cfg['preprocessing']
    # The trained checkpoint contains the complete model, including frozen tensors.
    model = model_class(None,
                             freeze_backbone=not cfg['unfreeze_backbone'],
                             image_size=cfg['imsize'], bpe_path=cfg['bpe_path'],
                             train_text_encoder=cfg['train_text_encoder'])
    model.load_state_dict(saved['model'], strict=True)
    model.cuda().eval()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    metadata = {k: v for k, v in saved.items() if k not in ('model', 'optimizer')}
    metadata.update(checkpoint=str(Path(args.checkpoint).resolve()),
                    evaluation_model='v2' if is_v2 else 'v1',
                    evaluation_preprocessing=cfg.get('preprocessing', 'groundbench_pad'),
                    threshold_rule='IoU > threshold', precision='FP32 with TF32',
                    coordinate_system='normalized padded image, boxes clamped to [0,1]')
    (output / 'checkpoint_metadata.json').write_text(json.dumps(metadata, indent=2))
    if args.diagnose_queries:
        groups = {}
        for name, param in model.named_parameters():
            group = ('adapter' if 'prompt_generators' in name else
                     'fusion_encoder' if 'transformer.encoder' in name else
                     'decoder' if 'transformer.decoder' in name else name.split('.')[0])
            stats = groups.setdefault(group, dict(total=0, trainable=0))
            stats['total'] += param.numel()
            stats['trainable'] += param.numel() if param.requires_grad else 0
        (output / 'parameter_groups.json').write_text(json.dumps(groups, indent=2))
    records = []
    for split in args.splits:
        loader = loader_builder(cfg['data_root'], cfg['dataset'], split,
                              imsize=cfg['imsize'], batch_size=args.batch_size,
                              num_workers=4, split_root=cfg['split_root'], **loader_options)
        values = []
        query_diagnostics = []
        with torch.inference_mode():
            for step, batch in enumerate(loader):
                rgb, thermal, captions, target, mask = unpack_batch(batch, torch.device('cuda'))
                result = model(rgb, thermal, captions, mask)
                prediction = result['pred_boxes']
                values.extend(aligned_iou(prediction, target).cpu().tolist())
                if args.diagnose_queries:
                    boxes = result['all_pred_boxes']
                    b, q, _ = boxes.shape
                    ious = aligned_iou(boxes.reshape(-1, 4),
                                       target[:, None].expand(-1, q, -1).reshape(-1, 4)).reshape(b, q)
                    order = result['pred_logits'].squeeze(-1).argsort(dim=1, descending=True)
                    ranked = ious.gather(1, order)
                    for j in range(b):
                        query_diagnostics.append(dict(
                            selected_iou=float(ranked[j, 0]),
                            best_iou_top5=float(ranked[j, :5].max()),
                            best_iou_all=float(ranked[j].max()),
                            selected_query=int(result['selected_query'][j]),
                            prediction=prediction[j].cpu().tolist(),
                            target=target[j].cpu().tolist()))
                if step % 20 == 0:
                    print(f'{split}: {step+1}/{len(loader)} batches', flush=True)
        (output / f'{split}_iou.json').write_text(json.dumps(values))
        record = dict(split=split, n=len(values),
                      **{f'Acc@{t}': 100 * sum(v > t for v in values) / len(values)
                         for t in (0.5, 0.7)},
                      equal_05=sum(v == 0.5 for v in values),
                      equal_07=sum(v == 0.7 for v in values))
        records.append(record)
        (output / 'metrics.json').write_text(json.dumps(records, indent=2))
        print(json.dumps(record), flush=True)
        if args.diagnose_queries:
            (output / f'{split}_query_diagnostics.json').write_text(json.dumps(query_diagnostics))
            summary = {key: {f'Acc@{t}': 100 * sum(r[key] > t for r in query_diagnostics) / len(values)
                             for t in (0.5, 0.7)}
                       for key in ('selected_iou', 'best_iou_top5', 'best_iou_all')}
            (output / f'{split}_query_summary.json').write_text(json.dumps(summary, indent=2))
            print('GT-assisted diagnostic only: ' + json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
