#!/usr/bin/env python3
"""Evaluate the official GroundAnything DLM endpoint on RGB GroundBench splits."""
import argparse
import base64
import hashlib
import json
import mimetypes
import tempfile
import numpy as np
import os
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener, urlopen

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "vendor/GroundAnything")]
from grounding_anything.protocol import validate_prompt_answer_pair, build_refer_bbox_prompt, canonicalize_phrase
from verify_mllm_zero_shot import box_iou_float32
from datasets.rgbt_grounding import split_path

HOME = ROOT.parents[1]
DATA_ROOT = str(HOME / 'RGBTGrounding/dataset_and_pretrain_model/datasets/VG')
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('val', 'test', 'testA', 'testB', 'testC')


def thermal_path(root, name):
    path = root / 'rgbtvg/rgbtvg-images/all/ir' / name
    if path.is_file(): return path
    if path.is_symlink():
        target = os.readlink(path)
        if target.startswith('../../'):
            moved = HOME / target[len('../../'):]
            if moved.is_file(): return moved
    raise FileNotFoundError(path)

def thermal_pixels(path):
    with Image.open(path) as image:
        mode = image.mode
        arr = np.asarray(image)
    if mode not in ('L', 'RGB', 'RGBA'): raise ValueError(mode)
    if arr.ndim == 3: arr = arr[..., 0]
    if arr.ndim != 2 or arr.dtype != np.uint8: raise ValueError('Expected stored uint8 channel')
    return np.ascontiguousarray(np.repeat(arr[..., None], 3, axis=2)), mode


def prepare_phrase(phrase: str) -> str:
    """Replace only whitespace control runs; retain the official safety validator.

    GroundBench contains two multi-paragraph MFAD descriptions. A line break
    is formatting rather than a change to the referring expression. Never
    strip reserved tokens, arbitrary controls, or words to force acceptance.
    Ordinary descriptions retain exactly their original official prompt.
    """
    result = []
    in_control_whitespace = False
    for char in phrase:
        control_whitespace = unicodedata.category(char) == 'Cc' and char.isspace()
        if control_whitespace:
            if not in_control_whitespace:
                result.append(' ')
        else:
            result.append(char)
        in_control_whitespace = control_whitespace
    return canonicalize_phrase(''.join(result))


def atomic_json(path: Path, payload):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def gt_box(record):
    xywh = [int(v) for v in record[2]]
    return [xywh[0], xywh[1], xywh[0] + xywh[2], xywh[1] + xywh[3]]


def inspect_predictions(path: Path, records):
    """Validate an immutable saved prefix before appending or skipping a split."""
    from rexseek_resume import read_rows
    if path.exists():
        for row in read_rows(path):
            if row.get("modality") != "T": raise ValueError("Non-thermal cached prediction")
    n = correct50 = correct70 = invalid = 0
    iou_sum = 0.0
    if path.exists():
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                if n >= len(records):
                    raise ValueError(f'Too many saved predictions in {path}')
                rec = records[n]
                if (row['index'] != n or row['filename'] != rec[0]
                        or row['caption'] != str(rec[3]) or row['gt_xyxy'] != gt_box(rec)):
                    raise ValueError(f'Saved prediction does not match annotation: {path}, index={n}')
                # Verify historical prompts are compatible with this whitespace fix.
                phrase = str(rec[3])
                expected = prepare_phrase(phrase)
                if 'input_phrase' in row:
                    if row['input_phrase'] != expected:
                        raise ValueError(f'Saved input text differs at {path}, index={n}')
                elif build_refer_bbox_prompt(phrase) != build_refer_bbox_prompt(expected):
                    raise ValueError(f'Legacy input prompt differs at {path}, index={n}')
                pred = row['pred_xyxy']
                iou = box_iou_float32(pred, row['gt_xyxy']) if pred is not None else 0.0
                if abs(iou - row['iou']) > 1e-5:
                    raise ValueError(f'Saved IoU does not match boxes at {path}, index={n}')
                n += 1
                correct50 += int(iou >= .5)
                correct70 += int(iou >= .7)
                invalid += int(pred is None)
                iou_sum += iou
    return n, correct50, correct70, invalid, iou_sum


def preflight(args, out, protocol):
    """Check every phrase and saved prefix before the first model request."""
    prepared = []
    changes = []
    errors = []
    for dataset in args.datasets:
        for split in args.splits:
            ann = split_path(args.split_root, dataset, split)
            ann_sha = sha256_file(ann)
            records = torch.load(ann, map_location='cpu', weights_only=False)
            if args.limit is not None:
                records = records[:args.limit]
            for index, rec in enumerate(records):
                thermal_path(args.data_root, rec[0])
                raw = str(rec[3])
                try:
                    clean = prepare_phrase(raw)
                    build_refer_bbox_prompt(clean)
                    if clean != unicodedata.normalize('NFC', raw).strip():
                        changes.append(dict(dataset=dataset, split=split, index=index,
                                            filename=rec[0], raw_phrase=raw, input_phrase=clean))
                except ValueError as exc:
                    errors.append(dict(dataset=dataset, split=split, index=index,
                                       filename=rec[0], error=str(exc)))
            folder = out / dataset
            final = folder / f'{split}_predictions.jsonl'
            partial = final.with_suffix('.jsonl.tmp')
            if final.exists() and partial.exists():
                raise ValueError(f'Both complete and partial predictions exist: {final}; refusing to guess')
            source = final if final.exists() else partial
            previous = protocol.get('annotation_sha256', {}).get(dataset, {}).get(split)
            metrics_file = out / 'metrics.json'
            if metrics_file.exists():
                previous = json.loads(metrics_file.read_text()).get(dataset, {}).get(split, {}).get('annotation_sha256', previous)
            if previous is not None and previous != ann_sha:
                raise ValueError(f'Annotation changed since previous evaluation: {ann}')
            stats = inspect_predictions(source, records)
            if final.exists() and stats[0] != len(records):
                raise ValueError(f'Completed prediction file has wrong length: {final}')
            prepared.append(dict(dataset=dataset, split=split, ann=ann, annotation_sha256=ann_sha,
                                 records=records, final=final, partial=partial, source=source, stats=stats))
    if errors:
        raise ValueError(f'{len(errors)} descriptions still fail official validation: {json.dumps(errors, ensure_ascii=False)}')
    return prepared, changes

def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def tokenizer_contract(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("added_tokens", [])
    mapping = {row["content"]: int(row["id"]) for row in rows}
    required = ["<|box_start|>", "<|box_end|>", "<0>", "<999>"]
    if any(token not in mapping for token in required):
        raise RuntimeError("GroundAnything tokenizer lacks required grounding tokens")
    coord_ids = [mapping[f"<{i}>"] for i in range(1000)]
    if coord_ids != list(range(coord_ids[0], coord_ids[0] + 1000)):
        raise RuntimeError("GroundAnything coordinate token ids are not contiguous")
    return dict(box_start_token_id=mapping["<|box_start|>"],
                box_end_token_id=mapping["<|box_end|>"],
                coord_token_min_id=coord_ids[0], coord_token_max_id=coord_ids[-1],
                coordinate_limit=4, expected_cardinality=1)


def infer_one(base_url: str, model: str, image_path: Path, phrase: str,
              contract: dict, max_tokens: int, timeout: float) -> dict:
    mime = mimetypes.guess_type(image_path.name)[0]
    if mime not in {"image/jpeg", "image/png", "image/webp"}:
        raise ValueError(f"unsupported RGB image type: {image_path.name}")
    prompt = build_refer_bbox_prompt(phrase)
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    payload = {
        "model": model, "temperature": 0, "top_p": 1.0,
        "max_tokens": max_tokens, "skip_special_tokens": False,
        "spaces_between_special_tokens": False,
        # Match the official single-target referring route: EOS may appear
        # before the DLM has emitted the spatial wrapper terminator.
        "ignore_eos": True, "stop": ["<|box_end|>"], "no_stop_trim": True,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
            {"type": "text", "text": prompt},
        ]}],
        "custom_params": {"gam_dlm_single_target": contract},
    }
    request = Request(base_url.rstrip("/") + "/chat/completions",
                      data=json.dumps(payload).encode("utf-8"),
                      headers={"Content-Type": "application/json"})
    # The cluster exports an HTTP proxy that can return 502 for loopback. The
    # official service is local, so bypass proxies for localhost endpoints.
    parsed_url = urlsplit(base_url)
    opener = (build_opener(ProxyHandler({}))
              if parsed_url.hostname in {"localhost", "127.0.0.1", "::1"}
              else None)
    response_context = opener.open(request, timeout=timeout) if opener else urlopen(request, timeout=timeout)
    with response_context as response:
        body = json.load(response)
    choice = body["choices"][0]
    raw = choice.get("message", {}).get("content")
    finish_reason = choice.get("finish_reason")
    if not isinstance(raw, str) or finish_reason != "stop":
        return dict(raw_answer=raw, finish_reason=finish_reason, parse_error="incomplete_or_nontext_response",
                    pred_xyxy=None, all_xyxy=[])
    try:
        entries = validate_prompt_answer_pair(prompt, raw, family="refer_bbox")
    except ValueError as exc:
        return dict(raw_answer=raw, finish_reason=finish_reason, parse_error=str(exc),
                    pred_xyxy=None, all_xyxy=[])
    coordinates = []
    for entry in entries:
        for box in entry.coordinates or ():
            coordinates.append([int(value) for value in box])
    return dict(raw_answer=raw, finish_reason=finish_reason, parse_error=None,
                pred_xyxy=coordinates[0] if coordinates else None, all_xyxy=coordinates,
                usage=body.get("usage"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=os.environ.get("GROUNDANYTHING_BASE_URL", "http://127.0.0.1:8101/v1"))
    parser.add_argument("--model", default="groundinganything")
    parser.add_argument("--tokenizer-json", type=Path, default=ROOT / "checkpoints/groundanything/tokenizer.json")
    parser.add_argument("--data-root", type=Path, default=Path(DATA_ROOT) / "image_data")
    parser.add_argument("--split-root", type=Path, default=Path(DATA_ROOT) / "ref_data_shuffled")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--splits", nargs="+", choices=("train",) + tuple(SPLITS),
                        default=("train",) + tuple(SPLITS))
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--limit", type=int, default=None,
                        help="evaluate only the first N records (for inference smoke tests)")
    parser.add_argument('--resume', action='store_true', help='Validate and reuse complete splits and saved partial prefixes')
    parser.add_argument('--check-only', action='store_true', help='Validate all prompts and resume files without model requests or writes')
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    out = args.output.resolve()
    if out.is_relative_to((ROOT/'runs/custom_official_rgb').resolve()):
        parser.error('RGB outputs protected')
    nonempty = out.exists() and any(out.iterdir())
    if nonempty and not args.resume:
        raise FileExistsError(f"refusing to overwrite existing output: {out}; use --resume to continue")
    protocol_path = out / 'protocol.json'
    previous_protocol = json.loads(protocol_path.read_text()) if protocol_path.exists() else {}
    integrity = json.loads((ROOT / 'checkpoints/groundanything/integrity_verified.json').read_text())
    if args.resume and nonempty:
        if not previous_protocol:
            raise ValueError('Cannot resume without protocol.json')
        for key, expected in (('record_limit', args.limit), ('rgb_only', False), ('modality', 'T'), ('evaluator_sha256', sha256_file(__file__)), ('checkpoint_integrity', integrity)):
            if previous_protocol.get(key) != expected:
                raise ValueError(f'Cannot resume: incompatible protocol field {key}')
        if args.max_tokens != previous_protocol.get('max_tokens', 512):
            raise ValueError('Cannot resume with different max_tokens')
        if args.model != previous_protocol.get('served_model_name', 'groundinganything'):
            raise ValueError('Cannot resume with different served model')
    prepared, changes = preflight(args, out, previous_protocol)
    summary = dict(status='passed', normalization='Replace runs of Unicode Cc whitespace by one ASCII space, then official NFC/trim/validation',
                   changes=changes, splits=[dict(dataset=p['dataset'], split=p['split'], n=len(p['records']),
                       saved_records=p['stats'][0], remaining=len(p['records'])-p['stats'][0],
                       annotation_sha256=p['annotation_sha256']) for p in prepared])
    print(f"Preflight passed: {len(prepared)} splits, {len(changes)} descriptions need whitespace normalization, "
          f"{sum(p['stats'][0] for p in prepared)} saved predictions reusable", flush=True)
    if args.check_only:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    out.mkdir(parents=True, exist_ok=True)
    contract = tokenizer_contract(args.tokenizer_json)
    image_root = args.data_root
    protocol = dict(model="GroundingPI/GroundAnything (official DLM)", rgb_only=False, modality="T", evaluator_sha256=sha256_file(__file__), rgb_evaluator_sha256=sha256_file(ROOT/"scripts/evaluate_groundanything_official.py"),
                    image_size="uint8 thermal first channel repeated3 at original size; lossless PNG to unchanged native processor",
                    selection="first returned bbox; request enforces one target; no GT selection",
                    decoding="official DLM denoise service, temperature=0, max_tokens=512",
                    coordinate_grid="0..999 mapped to original image pixels",
                    splits=list(args.splits), datasets=list(args.datasets),
                    record_limit=args.limit,
                    checkpoint_integrity=integrity,
                    metric="Acc@0.5 / Acc@0.7; malformed/missing output is a miss")
    # Preserve original protocol and append a provenance entry for each continuation.
    if previous_protocol:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        (out / f'protocol.before_resume.{stamp}.json').write_bytes(protocol_path.read_bytes())
        protocol = dict(previous_protocol)
    protocol.update(max_tokens=args.max_tokens, served_model_name=args.model,
                    decoding=f'official DLM denoise service, temperature=0, max_tokens={args.max_tokens}',
                    phrase_preprocessing=summary['normalization'])
    for p in prepared:
        protocol.setdefault('annotation_sha256', {}).setdefault(p['dataset'], {})[p['split']] = p['annotation_sha256']
    atomic_json(protocol_path, protocol)
    atomic_json(out / 'phrase_preflight.json', summary)
    if args.resume:
        with (out / 'resume_history.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(time_utc=datetime.now(timezone.utc).isoformat(),
                sources=[dict(path=str(p['source']), sha256=sha256_file(p['source']), n=p['stats'][0])
                         for p in prepared if p['source'].exists()])) + '\n')
    metrics = json.loads((out / 'metrics.json').read_text()) if (out / 'metrics.json').exists() else {}
    for plan in prepared:
        dataset, split = plan['dataset'], plan['split']
        ann, records = plan['ann'], plan['records']
        folder = out / dataset
        folder.mkdir(exist_ok=True)
        pred_file, partial = plan['final'], plan['partial']
        saved, correct50, correct70, invalid, iou_sum = plan['stats']
        started = time.perf_counter()
        if saved:
            print(f'Resume {dataset}/{split}: {saved}/{len(records)} predictions preserved', flush=True)
        if pred_file.exists():
            print(f'Skip completed {dataset}/{split}', flush=True)
        else:
            with partial.open('a', encoding='utf-8') as stream:
                for index in range(saved, len(records)):
                    record = records[index]
                    filename, _, xywh, phrase = record[:4]
                    image_path = thermal_path(image_root, filename)
                    thermal, storage_mode = thermal_pixels(image_path)
                    pixel_sha = hashlib.sha256(thermal.tobytes()).hexdigest()
                    with Image.open(image_path) as source:
                        width, height = source.size
                    input_phrase = prepare_phrase(str(phrase))
                    with tempfile.TemporaryDirectory(prefix='ga_t_', dir=os.environ.get('TMPDIR')) as tmp:
                        png = Path(tmp) / 'thermal.png'
                        Image.fromarray(thermal).save(png, format='PNG')
                        pred = infer_one(args.base_url, args.model, png, input_phrase,
                                         contract, args.max_tokens, args.timeout)
                    coords = pred["pred_xyxy"]
                    pixel_box = None
                    iou = 0.0
                    if coords:
                        pixel_box = [coords[0] / 999 * max(width - 1, 0),
                                     coords[1] / 999 * max(height - 1, 0),
                                     coords[2] / 999 * max(width - 1, 0),
                                     coords[3] / 999 * max(height - 1, 0)]
                        gt = [int(v) for v in xywh]
                        gt[2] += gt[0]
                        gt[3] += gt[1]
                        iou = box_iou_float32(pixel_box, gt)
                        correct50 += int(iou >= .5)
                        correct70 += int(iou >= .7)
                    else:
                        invalid += 1
                    iou_sum += iou
                    stream.write(json.dumps(dict(index=index, filename=filename,
                        caption=str(phrase), input_phrase=input_phrase, modality="T", thermal_storage_mode=storage_mode, thermal_pixels_sha256=pixel_sha, thermal_source=str(image_path),
                        phrase_whitespace_normalized=input_phrase != unicodedata.normalize('NFC', str(phrase)).strip(),
                        width=width, height=height,
                        gt_xyxy=[int(xywh[0]), int(xywh[1]), int(xywh[0])+int(xywh[2]), int(xywh[1])+int(xywh[3])],
                        pred_xyxy=pixel_box, normalized_box=coords, iou=iou,
                        raw_answer=pred["raw_answer"], finish_reason=pred["finish_reason"],
                        parse_error=pred["parse_error"], all_normalized_boxes=pred["all_xyxy"]),
                        ensure_ascii=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                    if (index + 1) % 20 == 0 or index + 1 == len(records):
                        os.fsync(stream.fileno())
                        n = index + 1
                        print(f"{dataset}/{split} {n}/{len(records)} Acc50={100*correct50/n:.2f} "
                              f"Acc70={100*correct70/n:.2f} invalid={invalid}", flush=True)
            partial.replace(pred_file)
        n = len(records)
        previous_result = metrics.get(dataset, {}).get(split, {})
        metrics.setdefault(dataset, {})[split] = dict(
            n=n, correct50=correct50, correct70=correct70, invalid=invalid,
            acc50=correct50/max(n, 1), acc70=correct70/max(n, 1),
            mean_iou=iou_sum/max(n, 1), seconds=previous_result.get('seconds', 0) + time.perf_counter()-started,
            resumed_records=saved, seconds_excludes_prior_partial=bool(saved and not previous_result),
            annotation_sha256=sha256_file(ann), prediction_file=str(pred_file))
        atomic_json(out / 'metrics.json', metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
