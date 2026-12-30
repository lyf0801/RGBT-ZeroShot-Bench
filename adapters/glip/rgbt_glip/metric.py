"""Top-one referring-expression accuracy; no oracle proposal selection.

Uses continuous xyxy IoU (no ``+1`` pixel convention), the ``1e-16`` union
epsilon in RGBT-GroundBench/utils/box_utils.py, and inclusive thresholds from
utils/eval_utils.py.  Predictions must be in the original-image coordinate
frame (GLIP ``predict(rescale=True)``).  No saved experiment outputs are read.

Read-only reference-source SHA256, audited 2026-09-21:
box_utils.py: 1633cd2a1368b93b24b64f5ab304d0f79fa5fdf0379d2e0385fcfe0109241fa0
eval_utils.py: 5d769e3039e1ce34a96c82ae6b74b331149b708a10ff3ec9d7be231cea271505
The local implementation below is numerically equivalent aligned-pair math,
not a runtime import from the reference project.
"""

import json
from pathlib import Path
from typing import Optional, Sequence

import torch
from mmengine.evaluator import BaseMetric

from mmdet.registry import METRICS


def groundbench_iou(prediction, target) -> float:
    """The official aligned continuous-coordinate bbox_iou arithmetic."""
    pred = torch.as_tensor(prediction, dtype=torch.float64).reshape(4)
    gt = torch.as_tensor(target, dtype=torch.float64).reshape(4)
    intersection = (torch.minimum(pred[2:], gt[2:]) -
                    torch.maximum(pred[:2], gt[:2])).clamp(min=0).prod()
    union = ((pred[2:] - pred[:2]).prod() +
             (gt[2:] - gt[:2]).prod() - intersection)
    return float(intersection / (union + 1e-16))


def _tensor(value):
    if hasattr(value, 'tensor'):
        value = value.tensor
    return torch.as_tensor(value).detach().cpu()


@METRICS.register_module()
class RGBTGroundingMetric(BaseMetric):
    """Score-ranked top-one localization accuracy in percent.

    Select the highest-score prediction, clip it to the original image's
    extent (equivalent to normalized coordinate clamping to [0, 1]), and
    compare with ``bbox_ori`` retained by the dataset.  Missing predictions
    count as IoU zero, rather than disappearing from the denominator.  An
    optional JSONL output contains current-run query-level predictions only.
    """

    default_prefix = None

    def __init__(self, thresholds: Sequence[float] = (0.5, 0.7),
                 collect_device: str = 'cpu', prefix: Optional[str] = None,
                 outfile: Optional[str] = None):
        super().__init__(collect_device=collect_device, prefix=prefix)
        self.thresholds = tuple(float(value) for value in thresholds)
        if not self.thresholds or any(not 0 < value <= 1 for value in self.thresholds):
            raise ValueError('IoU thresholds must be in (0, 1]')
        self.outfile = outfile

    def process(self, data_batch: dict, data_samples: Sequence[dict]) -> None:
        for sample in data_samples:
            # MMEngine normally calls process with DetDataSample.to_dict().
            if hasattr(sample, 'to_dict'):
                sample = sample.to_dict()
            if sample.get('flip', False):
                raise ValueError('Evaluation requires an unflipped test pipeline')
            target = _tensor(sample['bbox_ori']).double().reshape(4)
            height, width = sample['ori_shape'][:2]
            prediction = sample.get('pred_instances', {})
            boxes = _tensor(prediction.get('bboxes', [])).reshape(-1, 4)
            scores = _tensor(prediction.get('scores', [])).reshape(-1)
            if len(scores) != len(boxes):
                raise ValueError('Prediction boxes and scores must have equal length')
            if not torch.isfinite(scores).all() or not torch.isfinite(boxes).all():
                raise ValueError('Non-finite model predictions cannot be scored')
            if len(scores):
                top = int(scores.argmax())
                box = boxes[top].double().clone()
                box[0::2].clamp_(min=0, max=width)
                box[1::2].clamp_(min=0, max=height)
                if (box[2:] < box[:2]).any():
                    raise ValueError('Prediction is not an ordered xyxy box')
                iou = groundbench_iou(box, target)
                score, selected_box = float(scores[top]), box.tolist()
            else:
                iou, score, selected_box = 0., None, None
            self.results.append(dict(
                img_id=int(sample['img_id']),
                filename=sample.get('filename'),
                expression=sample.get('expression_original', sample.get('text')),
                bbox_gt=target.tolist(), bbox_pred=selected_box, score=score,
                iou=iou))

    def compute_metrics(self, results: list) -> dict:
        if not results:
            raise ValueError('Cannot evaluate an empty referring-expression split')
        ious = torch.tensor([item['iou'] for item in results], dtype=torch.float64)
        metrics = {f'Acc@{threshold:g}': float((ious >= threshold).double().mean() * 100)
                   for threshold in self.thresholds}
        metrics['mIoU'] = float(ious.mean() * 100)
        metrics['num_samples'] = len(results)
        if self.outfile:
            path = Path(self.outfile)
            path.parent.mkdir(parents=True, exist_ok=True)
            # Only called on the main process after distributed collection.
            with path.open('w', encoding='utf-8') as stream:
                for result in results:
                    stream.write(json.dumps(result, ensure_ascii=False) + '\n')
        return metrics
