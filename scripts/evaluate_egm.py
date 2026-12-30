#!/usr/bin/env python3
"""Official EGM-8B RGB-only zero-shot REC on all GroundBench splits."""
import argparse
import asyncio
import base64
import hashlib
import importlib.metadata
import json
import mimetypes
import sys
import time
from pathlib import Path

import httpx
import torch
from openai import AsyncOpenAI
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.rgbt_grounding import split_path
from egm_protocol import PROMPT_TEMPLATE, SAMPLING, parse_box, scale_bbox
from verify_mllm_zero_shot import box_iou_float32

DATA_ROOT = Path('../dataset_and_pretrain_model/datasets/VG')
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')


def sha256_file(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            result.update(block)
    return result.hexdigest()


def atomic_json(path, payload):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


async def infer_one(client, model, path, phrase, max_tokens):
    # Only RGB and the expression enter the model. GT is used after inference.
    encoded = base64.b64encode(path.read_bytes()).decode('ascii')
    mime = mimetypes.guess_type(path.name)[0] or 'image/jpeg'
    start = time.perf_counter()
    response = await client.chat.completions.create(
        model=model, messages=[dict(role='user', content=[
            dict(type='image_url', image_url=dict(url=f'data:{mime};base64,{encoded}', detail='high')),
            dict(type='text', text=PROMPT_TEMPLATE.format(sent=phrase)),
        ])], max_tokens=max_tokens,
        **{k: v for k, v in SAMPLING.items() if k not in ('top_k', 'repetition_penalty')},
        extra_body={k: SAMPLING[k] for k in ('top_k', 'repetition_penalty')})
    choice = response.choices[0]
    raw = choice.message.content
    box, route = parse_box(raw)
    return dict(normalized_box=box, raw_answer=raw, parse_route=route,
                reasoning_content=getattr(choice.message, 'reasoning_content', None),
                finish_reason=choice.finish_reason, usage=response.usage.model_dump() if response.usage else None,
                latency_s=time.perf_counter() - start)


async def run(args):
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Refusing to overwrite {out}; choose a new TASK_OUTPUT.')
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.model_path.resolve()
    integrity = json.loads((checkpoint / 'integrity_verified.json').read_text())
    expected = set(json.loads((checkpoint / 'model.safetensors.index.json').read_text())['weight_map'].values())
    if not expected.issubset(integrity['sha256']):
        raise RuntimeError('Official checkpoint download/hash verification is incomplete.')
    protocol = dict(
        model='nvidia/EGM-8B (final RL)', checkpoint_integrity=integrity,
        official_code_revision='cdadfdbb32740bfa0d41e6865201ae1462f09dd6',
        official_eval_sources={str(p.relative_to(ROOT)): sha256_file(p) for p in (
            ROOT / 'vendor/EGM/verl/scripts/sglang_infer.py',
            ROOT / 'vendor/EGM/verl/scripts/sglang_infer.sh')},
        rgb_only=True, target_dataset_training=False,
        preprocessing='Original RGB bytes -> official native SGLang/Qwen3VL processor; no external resize/pad',
        processor_config=json.loads((checkpoint / 'preprocessor_config.json').read_text()),
        prompt=PROMPT_TEMPLATE, generation=dict(**SAMPLING, max_tokens=args.max_tokens),
        chat_template=dict(source='official checkpoint chat_template.jinja; explicitly loaded to avoid path-name heuristic',
                           sha256=sha256_file(checkpoint / 'chat_template.jinja')),
        selection='Official parser: first bbox_2d, else first numeric quad, else last four numbers; no GT selection',
        coordinate_remap='Official scale_bbox: 0..1000 -> original dimensions; round and clip',
        precision='Official SGLang --dtype auto; resolved dtype in server_args.json/service.log',
        metric='Acc@0.5 / Acc@0.7 with float32 IoU >= threshold; invalid is a miss',
        seed=42, datasets=args.datasets, splits=args.splits, record_limit=args.limit,
        concurrency=args.concurrency,
        versions={p: importlib.metadata.version(p) for p in ('torch', 'transformers', 'sglang', 'openai')},
    )
    atomic_json(out / 'protocol.json', protocol)
    metrics = {}
    # Never send local model requests to cluster HTTP proxies.
    transport = httpx.AsyncClient(trust_env=False, timeout=args.timeout,
        limits=httpx.Limits(max_connections=args.concurrency + 2, max_keepalive_connections=args.concurrency))
    async with AsyncOpenAI(base_url=args.base_url, api_key='none', http_client=transport,
                           timeout=args.timeout, max_retries=0) as client:
        for dataset in args.datasets:
            for split in args.splits:
                ann = split_path(args.split_root, dataset, split)
                records = torch.load(ann, map_location='cpu', weights_only=False)
                total_records = len(records)
                if args.limit:
                    records = records[:args.limit]
                folder = out / dataset
                folder.mkdir(exist_ok=True)
                pred_file = folder / f'{split}_predictions.jsonl'
                started = time.perf_counter()
                n = c50 = c70 = invalid = length_stops = 0
                iou_sum = 0.0
                # Fixed-size waves bound pending tasks and persist every result promptly.
                # No retries or selecting a different answer based on its IoU.
                with pred_file.open('w', encoding='utf-8') as stream:
                    for start in range(0, len(records), args.concurrency):
                        wave = records[start:start + args.concurrency]
                        predictions = await asyncio.gather(*(
                            infer_one(client, args.model_name, args.data_root / 'rgbtvg/rgbtvg-images/all/rgb' / rec[0],
                                      str(rec[3]), args.max_tokens) for rec in wave))
                        for offset, (rec, result) in enumerate(zip(wave, predictions)):
                            filename, _, xywh, phrase = rec[:4]
                            path = args.data_root / 'rgbtvg/rgbtvg-images/all/rgb' / filename
                            with Image.open(path) as image:
                                width, height = image.size
                            coords = result['normalized_box']
                            pred = scale_bbox(coords, width, height) if coords is not None else None
                            gt = [int(v) for v in xywh]
                            gt[2] += gt[0]; gt[3] += gt[1]
                            iou = box_iou_float32(pred, gt) if pred is not None else 0.0
                            n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
                            invalid += int(pred is None)
                            length_stops += int(result['finish_reason'] == 'length')
                            iou_sum += iou
                            stream.write(json.dumps(dict(index=start + offset, filename=filename,
                                caption=str(phrase), width=width, height=height,
                                gt_xyxy=gt, pred_xyxy=pred, iou=iou, **result), ensure_ascii=False) + '\n')
                            if n % 20 == 0 or n == len(records):
                                print(f'{dataset}/{split} {n}/{len(records)} Acc50={100*c50/n:.2f} '
                                      f'Acc70={100*c70/n:.2f} invalid={invalid} length_stops={length_stops} '
                                      f'elapsed={time.perf_counter()-started:.1f}s', flush=True)
                        stream.flush()
                metrics.setdefault(dataset, {})[split] = dict(
                    n=n, full_split_n=total_records, correct50=c50, correct70=c70, invalid=invalid,
                    length_stops=length_stops, acc50=c50/max(n, 1), acc70=c70/max(n, 1),
                    mean_iou=iou_sum/max(n, 1), seconds=time.perf_counter()-started,
                    annotation_sha256=sha256_file(ann), prediction_file=str(pred_file))
                atomic_json(out / 'metrics.json', metrics)
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:8128/v1')
    parser.add_argument('--model-name', default='egm8b')
    parser.add_argument('--model-path', type=Path, default=ROOT / 'checkpoints/egm-8b')
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT / 'image_data')
    parser.add_argument('--split-root', type=Path, default=DATA_ROOT / 'ref_data_shuffled')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--concurrency', type=int, default=16)
    parser.add_argument('--max-tokens', type=int, default=4096)
    parser.add_argument('--timeout', type=float, default=900)
    args = parser.parse_args()
    if min(args.concurrency, args.max_tokens, args.timeout) <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error('limits, concurrency and timeout must be positive')
    asyncio.run(run(args))


if __name__ == '__main__':
    main()
