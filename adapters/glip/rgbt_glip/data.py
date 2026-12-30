"""Standalone, expression-level RGBT-GroundBench input adapters for GLIP.

The official PTH schema is ``(filename, {width, height}, xywh, expression,
...)``.  The box is top-left xywh, not centre-format xywh.  Following the
official ``datasets/data_loader.py::pull_item``, cast each xywh component to
integer *before* converting to xyxy.  No annotation is silently discarded.

Images become one HWC six-channel array [visible BGR, thermal x 3] before
geometric transforms.  Consequently resize, flip, and tensor padding cannot
sample different geometry for the two modalities.  Source files are read-only.
"""

from pathlib import Path
import re
from typing import Optional, Sequence

import numpy as np
from PIL import Image
import torch
import mmcv
from mmcv.transforms import BaseTransform

from mmdet.datasets import BaseDetDataset
from mmdet.datasets.transforms import PackDetInputs
from mmdet.datasets.transforms.transforms import FixScaleResize
from mmdet.datasets.transforms.transformers_glip import RandomFlip_GLIP
from mmdet.models.data_preprocessors import DetDataPreprocessor
from mmdet.registry import DATASETS, MODELS, TRANSFORMS


SUPPORTED_DATASETS = ('flir', 'm3fd', 'mfad')
MAIN_SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
ATTRIBUTE_GROUPS = {
    'scene': ('UB', 'SU', 'RR', 'HW', 'RS', 'ID', 'PL', 'IT', 'TN', 'BG',
              'CP', 'MK', 'WF'),
    'weather': ('FY', 'RY', 'SY', 'CY'),
    'illumination': ('VWL', 'WL', 'NL', 'SL'),
    'obj_size': ('NS', 'SS'),
    'occlusion': ('PO', 'HO'),
}


def annotation_path(data_root: str, dataset: str, split: str) -> Path:
    """Resolve a main or named attribute split without inspecting results."""
    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(f'Unsupported dataset {dataset!r}: {SUPPORTED_DATASETS}')
    root = Path(data_root) / 'ref_data_shuffled' / f'rgbtvg_{dataset}'
    if split not in MAIN_SPLITS:
        code = split[5:] if split.startswith('test_') else ''
        groups = [key for key, codes in ATTRIBUTE_GROUPS.items() if code in codes]
        if not groups:
            raise ValueError(f'Unsupported split {split!r}')
        root = root / groups[0]
    return root / f'rgbtvg_{dataset}_{split}.pth'


def parse_groundbench_record(record, index: int, rgb_root: Path,
                             thermal_root: Path,
                             preserve_float_boxes: bool = False) -> dict:
    """Parse one official record; keep the untouched expression and box frame."""
    if not isinstance(record, (tuple, list)) or len(record) < 4:
        raise ValueError(f'Record {index} is not an official RGB-T tuple')
    filename, size, xywh, expression = record[:4]
    if not isinstance(filename, str) or not isinstance(size, dict):
        raise ValueError(f'Record {index} has invalid filename/image metadata')
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError(f'Record {index} requires a nonempty expression string')
    width, height = int(size['width']), int(size['height'])
    values = np.asarray(xywh, dtype=np.float64)
    if values.shape != (4,) or not np.isfinite(values).all():
        raise ValueError(f'Record {index} has an invalid xywh box')
    # Original GroundBench boxes use the official integer conversion. Teacher
    # ensemble pseudo boxes are already averaged in xyxy and retain subpixel
    # coordinates; converting their xywh values here would shift the target.
    box = values.copy() if preserve_float_boxes else values.astype(np.int64)
    if width <= 0 or height <= 0 or box[2] <= 0 or box[3] <= 0:
        raise ValueError(f'Record {index} has non-positive image or box size')
    box[2:] += box[:2]
    bbox = box.astype(np.float32).tolist()
    if Path(filename).is_absolute() or '..' in Path(filename).parts:
        raise ValueError(f'Record {index} filename must stay inside image roots')
    return dict(
        img_id=index,
        img_path=str(rgb_root / filename),
        img_path2=str(thermal_root / filename),
        filename=filename,
        height=height,
        width=width,
        text=expression,
        expression_original=expression,
        tokens_positive=[[[0, len(expression)]]],
        custom_entities=False,
        # Immutable original-image target for rescale=True predictions.  The
        # training box below may subsequently be resized, flipped, or clipped.
        bbox_ori=bbox.copy(),
        source_bbox_xywh=values.tolist(),
        instances=[dict(bbox=bbox.copy(), bbox_label=0, ignore_flag=0)],
    )


@DATASETS.register_module()
class RGBTGroundingDataset(BaseDetDataset):
    """Read FLIR/M3FD/MFAD official PTH splits directly, one query per item.

    ``data_root`` is the VG directory containing ``image_data`` and
    ``ref_data_shuffled``.  ``ann_file`` and ``data_prefix`` optionally override
    local locations.  Label zero denotes this sample's *whole expression*;
    it is not a category-name replacement for the text.  Only trusted local
    annotation PTH files should be used, because PyTorch PTH is pickle-based.
    """

    METAINFO = dict(classes=('expression',))

    def __init__(self, data_root: str, dataset: str, split: str,
                 ann_file: Optional[str] = None,
                 data_prefix: Optional[dict] = None,
                 preserve_float_boxes: bool = False, **kwargs):
        self.dataset_name = dataset
        self.split_name = split
        self.preserve_float_boxes = bool(preserve_float_boxes)
        root = Path(data_root).expanduser().resolve()
        default_ann = annotation_path(str(root), dataset, split)
        if data_prefix is None:
            data_prefix = dict(img=f'image_data/{dataset}/rgb',
                               img2=f'image_data/{dataset}/ir')
        if set(data_prefix) != {'img', 'img2'}:
            raise ValueError('data_prefix must contain exactly img and img2')
        super().__init__(data_root=str(root), ann_file=str(ann_file or default_ann),
                         data_prefix=data_prefix, **kwargs)

    def load_data_list(self) -> list:
        # Explicit weights_only=False supports trusted official tuple caches on
        # newer PyTorch as well as the pinned baseline environment.
        records = torch.load(self.ann_file, map_location='cpu', weights_only=False)
        if not isinstance(records, (tuple, list)):
            raise ValueError(f'{self.ann_file} must contain a list of records')
        rgb_root, thermal_root = (Path(self.data_prefix[key])
                                  for key in ('img', 'img2'))
        return [parse_groundbench_record(
                    record, index, rgb_root, thermal_root,
                    preserve_float_boxes=self.preserve_float_boxes)
                for index, record in enumerate(records)]


@TRANSFORMS.register_module()
class LoadRGBTImageFromFile(BaseTransform):
    """Read registered visible/thermal images and concatenate six channels.

    Pillow's first RGB thermal channel matches the official loader when the
    stored thermal image has three channels.  Grayscale thermal is simply
    replicated.  Both inputs must be 8-bit display images in the same frame.
    """

    def __init__(self, to_float32: bool = False):
        self.to_float32 = to_float32

    def transform(self, results: dict) -> dict:
        with Image.open(results['img_path']) as image:
            rgb = np.asarray(image.convert('RGB'))
        with Image.open(results['img_path2']) as image:
            thermal = np.asarray(image)
        if thermal.ndim == 3:
            thermal = thermal[..., 0]
        if thermal.ndim != 2 or thermal.dtype != np.uint8:
            raise ValueError('Expected an 8-bit grayscale/RGB thermal image')
        if rgb.shape[:2] != thermal.shape:
            raise ValueError(f'RGB/T spatial mismatch: {rgb.shape[:2]} vs '
                             f'{thermal.shape}; pre-registration is required')
        expected = (results['height'], results['width'])
        if rgb.shape[:2] != expected:
            raise ValueError(f'Image/annotation shape mismatch: '
                             f'{rgb.shape[:2]} vs {expected}')
        thermal = np.repeat(thermal[..., None], 3, axis=2)
        image = np.concatenate((rgb[..., ::-1], thermal), axis=2)
        results['img'] = image.astype(np.float32) if self.to_float32 else image
        results['img_shape'] = image.shape[:2]
        results['ori_shape'] = image.shape[:2]
        results['scale_factor'] = (1., 1.)
        results['flip'] = False
        results['flip_direction'] = None
        return results


@TRANSFORMS.register_module()
class RGBTResize(FixScaleResize):
    """GLIP's fixed-rounding resize with identical geometry for both streams.

    With keep_ratio=True, scale=(1333, 800) limits the long/short edges. Both
    three-channel images use Pillow interpolation at the exact same final
    dimensions; boxes use the resulting x/y scale factors once.
    """

    def __init__(self, *args, backend='pillow', **kwargs):
        super().__init__(*args, backend=backend, **kwargs)

    def _resize_img(self, results: dict) -> None:
        paired = results['img']
        results['img'] = paired[..., :3]
        super()._resize_img(results)
        height, width = results['img_shape']
        thermal = mmcv.imresize(paired[..., 3:], (width, height),
                               interpolation=self.interpolation,
                               backend=self.backend)
        results['img'] = np.concatenate((results['img'], thermal), axis=2)

    def transform(self, results: dict) -> dict:
        if results['img'].ndim != 3 or results['img'].shape[2] != 6:
            raise ValueError('RGBTResize expects a six-channel paired image')
        return super().transform(results)


def _flip_expression(expression: str) -> str:
    mapping = {'left': 'right', 'right': 'left',
               'leftmost': 'rightmost', 'rightmost': 'leftmost'}

    def replace(match):
        word = match.group()
        replacement = mapping[word.lower()]
        if word.isupper():
            return replacement.upper()
        if word[0].isupper():
            return replacement.capitalize()
        return replacement

    return re.sub(r'\b(leftmost|rightmost|left|right)\b', replace,
                  expression, flags=re.IGNORECASE)


@TRANSFORMS.register_module()
class RGBTGroundingRandomFlip(RandomFlip_GLIP):
    """Synchronized horizontal flip, including left/right expression terms.

    Geometry is shared because both modalities are in the same array.  This
    optional training transform also rebuilds the whole-expression span after
    changing text. Training must use ``GTBoxSubOne_GLIP`` after annotations
    and before resize: inherited GLIP flipping uses ``W - 1 - x``, matching
    the head's inclusive boxes. Validation/test retain the untouched original
    target in ``bbox_ori`` and must not apply random flips.
    """

    def __init__(self, prob: float = 0.5, direction: str = 'horizontal'):
        if direction != 'horizontal':
            raise ValueError('Only horizontal expression-aware flips are supported')
        super().__init__(prob=prob, direction=direction)

    def transform(self, results: dict) -> dict:
        results = super().transform(results)
        if results['flip']:
            results['text'] = _flip_expression(results['text'])
            results['tokens_positive'] = [[[0, len(results['text'])]]]
        return results


@TRANSFORMS.register_module()
class PackRGBTGroundingInputs(PackDetInputs):
    """Pack CHW six-channel inputs and GLIP's explicit full-query metadata."""

    def __init__(self, meta_keys: Optional[Sequence[str]] = None):
        required = ('img_id', 'img_path', 'img_path2', 'filename', 'ori_shape',
                    'img_shape', 'scale_factor', 'flip', 'flip_direction',
                    'text', 'expression_original', 'tokens_positive',
                    'custom_entities', 'bbox_ori', 'source_bbox_xywh')
        super().__init__(meta_keys=tuple(dict.fromkeys(required + tuple(meta_keys or ()))))

    def transform(self, results: dict) -> dict:
        if results['img'].ndim != 3 or results['img'].shape[2] != 6:
            raise ValueError('PackRGBTGroundingInputs requires six channels')
        if len(results.get('gt_bboxes', [])) != 1:
            raise ValueError('Each referring-expression sample must have one box')
        return super().transform(results)


@MODELS.register_module()
class RGBTDetDataPreprocessor(DetDataPreprocessor):
    """Stock detection preprocessing with six-channel normalization buffers.

    MMEngine 0.x restricts its constructor to one/three mean/std entries, even
    though its forward operation supports arbitrary channel counts.  Register
    six-entry buffers after the stock constructor; otherwise reuse normalization,
    spatial padding, box conversion, and detection metainfo unmodified.  No
    channel conversion is performed: visible arrives in BGR, thermal is repeated.
    """

    def __init__(self, mean: Sequence[float], std: Sequence[float],
                 bgr_to_rgb: bool = False, rgb_to_bgr: bool = False,
                 pad_to_size: Optional[int] = None, **kwargs):
        if bgr_to_rgb or rgb_to_bgr:
            raise ValueError('RGB-T six-channel input must retain BGR order')
        if len(mean) != 6 or len(std) != 6:
            raise ValueError('RGBTDetDataPreprocessor requires six mean/std values')
        if not np.isfinite(mean).all() or not np.isfinite(std).all() or min(std) <= 0:
            raise ValueError('Mean/std must be finite and std must be positive')
        if kwargs.get('batch_augments'):
            raise ValueError('Use paired pipeline transforms, not batch_augments')
        super().__init__(mean=None, std=None, bgr_to_rgb=False, rgb_to_bgr=False,
                         **kwargs)
        if pad_to_size is not None and (
                pad_to_size <= 0 or pad_to_size % self.pad_size_divisor):
            raise ValueError('pad_to_size must be a positive multiple of pad_size_divisor')
        self.pad_to_size = pad_to_size
        self.register_buffer('mean', torch.tensor(mean).float().view(6, 1, 1), False)
        self.register_buffer('std', torch.tensor(std).float().view(6, 1, 1), False)
        self._enable_normalize = True

    def forward(self, data: dict, training: bool = False) -> dict:
        inputs = data['inputs']
        if isinstance(inputs, torch.Tensor):
            valid = inputs.ndim == 4 and inputs.shape[1] == 6
        else:
            valid = bool(inputs) and all(item.ndim == 3 and item.shape[0] == 6
                                         for item in inputs)
        if not valid:
            raise ValueError('Expected NCHW or a list of CHW six-channel tensors')
        result = super().forward(data, training=training)
        if self.pad_to_size is not None:
            height, width = result['inputs'].shape[-2:]
            if max(height, width) > self.pad_to_size:
                raise ValueError('Resized image exceeds fixed square canvas')
            result['inputs'] = torch.nn.functional.pad(
                result['inputs'], (0, self.pad_to_size - width,
                                   0, self.pad_to_size - height), value=0.)
            # Normalized zero corresponds to the configured channel means.
            # No top/left padding -> no GT translation or inverse offset.
            for sample in result['data_samples'] or []:
                sample.set_metainfo(dict(
                    batch_input_shape=(self.pad_to_size, self.pad_to_size),
                    pad_shape=(self.pad_to_size, self.pad_to_size)))
        return result
