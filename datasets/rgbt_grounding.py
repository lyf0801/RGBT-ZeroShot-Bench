"""RGB-T grounding dataset, compatible with GroundBench's .pth annotations.

The implementation lives entirely in this project. Box conversion, condition
split routing, RGB/T normalization and resize/padding follow GroundBench.
"""
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from . import transforms as T


NORMALIZATION = {
    'rgbtvg_flir': ([.631, .6401, .632, .5337], [.2152, .227, .2439, .2562]),
    'rgbtvg_m3fd': ([.5013, .5067, .4923, .3264], [.1948, .1989, .2117, .199]),
    'rgbtvg_mfad': ([.4733, .4695, .4622, .3393], [.1654, .1646, .1749, .2063]),
    'rgbtvg_mixup': ([.5103, .5111, .502, .3735], [.1926, .1973, .2091, .2289]),
}


def split_path(split_root, dataset, split):
    root = Path(split_root) / dataset
    if split.startswith('test_'):
        tag = split.split('_', 1)[1].upper()
        if tag in {'FY', 'RY', 'SY', 'CY'}:
            group = 'weather'
        elif tag in {'VWL', 'WL', 'NL', 'SL'}:
            group = 'illumination'
        elif tag in {'NS', 'SS'}:
            group = 'obj_size'
        elif tag in {'PO', 'HO'}:
            group = 'occlusion'
        else:
            group = 'scene'
        root = root / group
    return root / f'{dataset}_{split}.pth'


def make_transforms(dataset, split, size, normalization='sam3'):
    # Official SAM3 image processor uses (pixel/255 - .5) / .5.
    mean, std = [.5] * 4, [.5] * 4
    if normalization == 'groundbench':
        mean, std = NORMALIZATION[dataset]
    elif normalization != 'sam3':
        raise ValueError(f'Unknown normalization: {normalization}')
    if split in {'train', 'train_pseudo'}:
        # Same enabled defaults as the original baseline: long-side resize,
        # color jitter, no crop/flip/blur/translation augmentation.
        return T.Compose([
            T.RandomSelect(T.RandomResize([size]), T.RandomResize([size]), p=0.),
            T.ColorJitter(.4, .4, .4), T.GaussianBlur(aug_blur=False),
            T.ToTensor(), T.NormalizeAndPad(mean=mean, std=std, size=size),
        ])
    return T.Compose([T.RandomResize([size]), T.ToTensor(),
                      T.NormalizeAndPad(mean=mean, std=std, size=size)])


class RGBTGroundingDataset(Dataset):
    def __init__(self, data_root, split_root, dataset, split,
                 image_size=224, normalization='sam3'):
        if dataset not in NORMALIZATION:
            raise ValueError(f'Unsupported RGB-T dataset: {dataset}')
        self.image_root = Path(data_root) / 'rgbtvg/rgbtvg-images/all'
        self.records = []
        for part in ('train', 'val') if split == 'trainval' else (split,):
            path = split_path(split_root, dataset, part)
            if not path.is_file():
                raise FileNotFoundError(f'Missing annotation split: {path}')
            # The trusted local benchmark cache contains Python/numpy records.
            self.records.extend(torch.load(path, map_location='cpu', weights_only=False))
        self.transform = make_transforms(dataset, split, image_size, normalization)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        filename, _, box, phrase = self.records[index][:4]
        with Image.open(self.image_root / 'rgb' / filename) as image:
            rgb = np.asarray(image.convert('RGB'))
        with Image.open(self.image_root / 'ir' / filename) as image:
            thermal = np.asarray(image)
        if thermal.ndim == 3:
            thermal = thermal[..., 0]
        if thermal.shape != rgb.shape[:2]:
            raise ValueError(f'Unaligned RGB/T image sizes: {filename}')
        combined = Image.fromarray(np.concatenate((rgb, thermal[..., None]), axis=-1))
        # Preserve annotation conversion used by GroundBench (xywh pixels).
        box = np.asarray(box, dtype=int).copy()
        box[2:] += box[:2]
        sample = self.transform(dict(img=combined, box=torch.tensor(box).float(),
                                     text=phrase.lower()))
        # Raw expressions are tokenized by SAM3's native BPE encoder.
        return sample['img'], sample['mask'], sample['text'], sample['box']
