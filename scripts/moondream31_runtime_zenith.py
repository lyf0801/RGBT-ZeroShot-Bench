"""Native official Photon detect, without hand-written coordinate prompts."""
import dataclasses
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / 'configs/moondream31_rgb_zenith.json'
CONFIG = json.loads(CONFIG_PATH.read_text())


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def verify(checkpoint, root):
    source = Path(root) / 'configs/references/moondream31/official_repository_files.json'
    metadata = json.loads(source.read_text())
    if any(metadata[k] != CONFIG[k] for k in ('repo', 'revision')):
        raise ValueError('Wrong official checkpoint revision')
    hashes = {}
    for entry in metadata['files']:
        name = entry['rfilename']
        if name not in ('config.json', 'model.safetensors'):
            continue
        path = Path(checkpoint) / name
        if path.stat().st_size != entry['size']:
            raise ValueError(f'Official file size mismatch: {path}')
        hashes[name] = sha256(path)
        if entry.get('lfs'):
            if hashes[name] != entry['lfs']['sha256']:
                raise ValueError(f'Official LFS hash mismatch: {path}')
        else:
            data = path.read_bytes()
            if hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest() != entry['blobId']:
                raise ValueError(f'Official Git hash mismatch: {path}')
    tokenizer = Path(root) / 'checkpoints/moondream-starmie-v1/tokenizer.json'
    token_meta = json.loads((Path(root) / 'configs/references/moondream31/tokenizer_manifest.json').read_text())
    if token_meta['sha'] != CONFIG['tokenizer_revision']:
        raise ValueError('Tokenizer revision mismatch')
    token_entry = next(f for f in token_meta['siblings'] if f['rfilename'] == 'tokenizer.json')
    data = tokenizer.read_bytes()
    expected = token_entry.get('lfs', {}).get('sha256')
    if expected:
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError('Official tokenizer LFS hash mismatch')
    elif hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest() != token_entry['blobId']:
        raise ValueError('Official tokenizer Git hash mismatch')
    return dict(repo=CONFIG['repo'], revision=CONFIG['revision'], sha256=hashes,
                manifest_sha256=sha256(source), tokenizer_sha256=sha256(tokenizer),
                tokenizer_revision=CONFIG['tokenizer_revision'])


def sample_seed(dataset, split, index, filename, caption):
    identity = json.dumps([2026, CONFIG['repo'], dataset, split, index, filename, caption], ensure_ascii=False)
    return int.from_bytes(hashlib.sha256(identity.encode()).digest()[:4], 'big')


def parse_response(response, width, height):
    boxes = []
    for obj in response.get('objects', []):
        try:
            values = [float(obj[k]) for k in ('x_min', 'y_min', 'x_max', 'y_max')]
            valid = all(math.isfinite(v) for v in values) and values[0] < values[2] and values[1] < values[3]
            boxes.append([v*s for v,s in zip(values, (width, height, width, height))] if valid else None)
        except (KeyError, TypeError, ValueError):
            boxes.append(None)
    pred = boxes[0] if boxes else None
    return dict(pred_xyxy=pred, candidate_boxes=boxes,
                parse_error=None if pred is not None else 'empty_or_invalid_first_native_object')


class Runtime:
    def __init__(self, checkpoint, device):
        import moondream as md
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        print('Initializing official Photon engine, including native CUDA graphs...', flush=True)
        self.model = md.vl(local=True, model=CONFIG['model_identifier'],
            model_path=str(Path(checkpoint) / 'model.safetensors'),
            tokenizer_path=str(ROOT / 'checkpoints/moondream-starmie-v1/tokenizer.json'),
            device=str(self.device), **CONFIG['runtime_overrides'])
        runtime = self.model._engine.runtime
        self.loading = dict(model=CONFIG['model_identifier'],
            runtime_config=json.loads(json.dumps(dataclasses.asdict(runtime._cfg), default=str)),
            native_config=dataclasses.asdict(runtime.config),
            dtype=str(runtime.dtype), kv_cache_dtype=str(runtime.kv_cache_dtype),
            native_module_class=type(runtime.model).__name__,
            quantization='Official checkpoint FP8 MoE retained; not an extra benchmark quantization')

    def __call__(self, image_path, phrase, seed):
        torch.manual_seed(seed)
        with Image.open(image_path) as opened:
            image = opened.convert('RGB')
        width, height = image.size
        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        started = time.perf_counter()
        response = self.model.detect(image, phrase)
        torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - started
        return dict(**parse_response(response, width, height), response=response,
            prompt=phrase, seed=seed, original_size=[width, height],
            inference_seconds=elapsed, sample_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
            sample_peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device))

    def close(self):
        self.model.close()
