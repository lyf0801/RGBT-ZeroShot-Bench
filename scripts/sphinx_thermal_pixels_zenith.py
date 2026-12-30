"""Original-size thermal repeat3, collision-safe lossless cache for unchanged SPHINX runtime image loader."""
import hashlib
import os
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from realvlgr1_thermal_pixels import resolve_image, thermal_image
ROOT = Path(__file__).resolve().parents[1]

def thermal_png(path):
    image, digest = thermal_image(path)
    cache = ROOT / 'runs/task_tmp/sphinx_t_pixels'
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f'{digest}_{image.width}x{image.height}.png'
    if target.exists():
        with Image.open(target) as saved:
            if saved.mode != 'RGB' or saved.size != image.size or hashlib.sha256(np.asarray(saved).tobytes()).hexdigest() != digest:
                raise ValueError(f'Thermal cache pixels differ: {target}')
    else:
        fd, tmp = tempfile.mkstemp(prefix=target.stem + '.', suffix='.png', dir=cache)
        os.close(fd)
        try:
            image.save(tmp, format='PNG')
            os.replace(tmp, target)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    return target, digest
