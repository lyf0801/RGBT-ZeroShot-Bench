"""Check per-dataset image paths and optionally create a relocatable dataset directory."""
import argparse
from pathlib import Path
import os
import shutil

from metrics import annotation_root, annotations, DATASETS, SPLITS


def inventory(source):
    owners = {}
    ann = annotation_root(source)
    for dataset in DATASETS:
        short = dataset.split('_')[-1]
        records = ann / dataset
        filenames = set()
        for split in (*SPLITS, 'train'):
            file = records / f'{dataset}_{split}.pth'
            if split == 'train' and not file.exists():
                continue
            for row in annotations(file):
                name = row[0]
                if not name or Path(name).name != name or name in ('.', '..'):
                    raise ValueError(f'Invalid image name in {file}: {name!r}')
                if owners.setdefault(name, short) != short:
                    raise ValueError(f'Conflicting image name across datasets: {name}')
                filenames.add(name)
        for channel in ('rgb', 'ir'):
            folder = source / 'image_data' / short / channel
            available = {entry.name for entry in os.scandir(folder) if entry.is_file()}
            missing = filenames - available
            if missing:
                raise FileNotFoundError(f'{folder}: {len(missing)} missing, e.g. {min(missing)}')
        print(f'{dataset}: {len(filenames)} referenced pairs', flush=True)
    if not owners:
        raise ValueError('No image pairs in annotation files')
    return owners


def link(target, alias):
    alias.symlink_to(os.path.relpath(target, alias.parent))


def prepare(source, destination, owners):
    # Never replace an existing directory, file or symlink.
    destination.mkdir(parents=True, exist_ok=False)
    try:
        # Only the private workspace needs the original launchers' directory name.
        ann = annotation_root(source)
        splits = destination / 'ref_data_shuffled'
        splits.mkdir()
        for dataset in DATASETS:
            link(ann / dataset, splits / dataset)
        data = destination / 'image_data'
        data.mkdir()
        for ds in sorted(set(owners.values())):
            link(source / 'image_data' / ds, data / ds)
        for channel in ('rgb', 'ir'):
            folder = data / 'rgbtvg/rgbtvg-images/all' / channel
            folder.mkdir(parents=True)
            for name, ds in owners.items():
                link(data / ds / channel / name, folder / name)
    except BaseException:
        shutil.rmtree(destination)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Directory containing the extracted annotations and image_data/')
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument('--check-only', action='store_true')
    output.add_argument('--destination', type=Path, help='New dataset directory in the inference workspace')
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    if args.destination and (source in args.destination.resolve().parents or
                             os.path.lexists(args.destination)):
        parser.error('Use a new destination outside the original dataset directory')
    pairs = inventory(source)
    if args.destination:
        prepare(source, args.destination.absolute(), pairs)
        print(f'Created {2 * len(pairs)} relative image links at {args.destination}')
    else:
        print(f'Checked source files for {len(pairs)} image pairs')


if __name__ == '__main__':
    main()
