"""Original-size uint8 thermal channel replicated exactly; atomic per-process cache writes."""
import hashlib
import os
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
def resolve_image(root, name):
    source = root/'rgbtvg/rgbtvg-images/all/ir'/name
    if source.is_file():
        return source
    if source.is_symlink():
        target = os.readlink(source)
        if target.startswith('../../'):
            relocated = ROOT.parents[1]/target[len('../../'):]
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(source)

def thermal_png(source):
    with Image.open(source) as image:
        a = np.asarray(image)
    if a.ndim == 3:
        a = a[..., 0]
    if a.ndim != 2 or a.dtype != np.uint8:
        raise ValueError(f'Expected uint8 thermal channel: {source}')
    rgb = np.ascontiguousarray(np.repeat(a[..., None], 3, axis=2))
    digest = hashlib.sha256(rgb.tobytes()).hexdigest()
    cache = ROOT/'runs/task_tmp/visionreasoner_t_pixels'
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache/f'{digest}_{rgb.shape[1]}x{rgb.shape[0]}.png'
    if not dest.exists():
        fd, temporary = tempfile.mkstemp(dir=cache, suffix='.png')
        os.close(fd)
        try:
            Image.fromarray(rgb).save(temporary)
            os.replace(temporary, dest)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    return dest, digest
