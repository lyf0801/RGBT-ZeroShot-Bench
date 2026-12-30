"""Resolve only unambiguous moved image links in the GroundBench layout."""
from contextlib import contextmanager
import os
import tempfile
from pathlib import Path


def relocated_image(path):
    """Return the local source if the original link names the same image and channel."""
    path = Path(path)
    channel = path.parent.name
    if channel not in ('ir', 'rgb') or path.parts[-6:-2] != (
            'image_data', 'rgbtvg', 'rgbtvg-images', 'all'):
        return None
    target = Path(os.readlink(path))
    if len(target.parts) < 4:
        return None
    image_root, dataset, view, filename = target.parts[-4:]
    if (image_root != 'image_data' or dataset not in ('flir', 'm3fd', 'mfad')
            or view != channel or filename != path.name):
        return None
    local = path.parents[4] / dataset / channel / filename
    return local if local.is_file() else None



@contextmanager
def rgb_image_root(data):
    """Prefer the dataset itself. Only build a private view for moved links."""
    data = Path(data).absolute()
    relative = Path('rgbtvg/rgbtvg-images/all/rgb')
    source = data / relative
    if not source.is_dir():
        raise FileNotFoundError(source)
    entries = list(source.iterdir())
    if all(entry.is_file() for entry in entries):
        yield data
        return
    with tempfile.TemporaryDirectory(prefix='rgbt-images-') as tmp:
        view = Path(tmp)
        (view / relative).mkdir(parents=True)
        for entry in entries:
            target = entry if entry.is_file() else (relocated_image(entry) if entry.is_symlink() else None)
            if target is None:
                raise FileNotFoundError(f'Cannot resolve RGB source {entry}')
            (view / relative / entry.name).symlink_to(target)
        yield view
