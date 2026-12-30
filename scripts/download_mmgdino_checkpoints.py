#!/usr/bin/env python3
"""Download and verify released MM-Grounding-DINO Swin-B and Swin-L weights."""
import argparse
import hashlib
import os
import time
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "swin-b": {
        "url": "https://download.openmmlab.com/mmdetection/v3.0/mm_grounding_dino/grounding_dino_swin-b_pretrain_obj365_goldg_v3det/grounding_dino_swin-b_pretrain_obj365_goldg_v3de-f83eef00.pth",
        "sha256_prefix": "f83eef00",
        "filename": "grounding_dino_swin-b_pretrain_obj365_goldg_v3det-f83eef00.pth",
    },
    "swin-l": {
        "url": "https://download.openmmlab.com/mmdetection/v3.0/mm_grounding_dino/grounding_dino_swin-l_pretrain_obj365_goldg/grounding_dino_swin-l_pretrain_obj365_goldg-34dcdc53.pth",
        "sha256_prefix": "34dcdc53",
        "filename": "grounding_dino_swin-l_pretrain_obj365_goldg-34dcdc53.pth",
    },
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(name, destination):
    info = MODELS[name]
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_suffix(destination.suffix + ".part")
    if destination.is_file():
        digest = sha256(destination)
        if digest.startswith(info["sha256_prefix"]):
            print(f"already verified {name}: {destination} sha256={digest}", flush=True)
            return
        destination.unlink()
    session = requests.Session()
    session.headers["User-Agent"] = "SAM3Grounding-MM-Grounding-DINO/1.0"
    for attempt in range(5):
        offset = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with session.get(info["url"], headers=headers, stream=True, timeout=(30, 120)) as response:
                if offset and response.status_code != 206:
                    part.unlink(missing_ok=True)
                    raise RuntimeError(f"Server did not honor resume request (HTTP {response.status_code})")
                response.raise_for_status()
                mode = "ab" if offset else "wb"
                with part.open(mode) as stream:
                    for block in response.iter_content(chunk_size=8 * 1024 * 1024):
                        if block:
                            stream.write(block)
                            stream.flush()
                            os.fsync(stream.fileno())
            digest = sha256(part)
            if not digest.startswith(info["sha256_prefix"]):
                raise RuntimeError(f"SHA256 mismatch for {part}: {digest}")
            part.replace(destination)
            print(f"verified {name}: {destination} sha256={digest}", flush=True)
            return
        except Exception:
            if attempt == 4:
                raise
            print(f"download retry {attempt + 1}/5 for {name}; saved bytes={part.stat().st_size if part.exists() else 0}", flush=True)
            time.sleep(min(2 ** attempt, 30))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=tuple(MODELS))
    parser.add_argument("--directory", type=Path, default=ROOT / "checkpoints")
    args = parser.parse_args()
    for name in args.variants or MODELS:
        download(name, args.directory / MODELS[name]["filename"])


if __name__ == "__main__":
    main()
