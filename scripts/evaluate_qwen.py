#!/usr/bin/env python3
"""Qwen RGB/T single-target REC evaluation.

Uses original-size images through AutoProcessor.apply_chat_template(tokenize=True).
Uses the shared single-target REC prompt. Family-native coordinate units
are fixed in the protocol and parser. This is not an unchanged author REC prompt. Multiple final boxes
are invalid under the benchmark submission rule; no GT-dependent box reducer.
"""
import argparse
from collections import Counter
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
from rec_paths import output_path
from qwen_rec_io import (
    DATASETS, SPLITS, VERSIONS, PROMPT, PROMPT_SOURCE, SINGLE_BOX_POLICY,
    TASK_PROMPT, AUTHOR_REC_TASK, QWEN3_AUTHOR_PROMPT_SOURCE, COORDINATE_SOURCE,
    append_row, atomic_json, box_iou, decode_single_box, image_path, jsonable,
    load_image, model_spec, portable_file, read_rows, sample_identity, sha256, writer_lock,
)


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', choices=('qwen2vl','qwen25vl','qwen3vl','qwen35','qwen38'), default='qwen3vl')
    parser.add_argument('--size', choices=('2b','4b','8b','7b','9b','0.8b','27b'), required=True)
    parser.add_argument('--modality', choices=('RGB', 'T'), required=True)
    parser.add_argument('--model', type=Path)
    data = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
    parser.add_argument('--data-root', type=Path, default=data / 'image_data')
    parser.add_argument('--split-root', type=Path, default=data / 'ref_data_shuffled')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--limit', type=int, help='Per-split diagnostic limit; saved in protocol; never mixed with full')
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check-only', action='store_true', help='CPU annotation/model-asset/preprocessor checks; no model load')
    parser.add_argument('--verify-weights', action='store_true', help='Read all weight files and compare official pinned hashes')
    parser.add_argument('--max-memory-gib', type=float, default=None,
                        help='Optional allocator budget; runtime only, does not change inference protocol')
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive')
    if len(set(args.datasets)) != len(args.datasets) or len(set(args.splits)) != len(args.splits):
        parser.error('Duplicate datasets or splits are not allowed')
    if args.max_memory_gib is not None and args.max_memory_gib <= 0:
        parser.error('--max-memory-gib must be positive')
    try:
        args.spec = model_spec(args.family,args.size)
    except ValueError as error:
        parser.error(str(error))
    args.model = (args.model or ROOT / 'checkpoints' / args.spec['folder']).resolve()
    args.output = output_path(ROOT, args.spec['legacy_slug'], args.modality, args.output, args.limit, parser)
    return args


def check_model(args):
    repo, revision = args.spec['repo'], args.spec['revision']
    folder = args.model
    required = ['config.json', 'preprocessor_config.json',
                'tokenizer_config.json', 'tokenizer.json', 'integrity_verified.json']
    for filename in required:
        if not (folder / filename).is_file():
            raise FileNotFoundError(folder / filename)
    integrity = json.loads((folder / 'integrity_verified.json').read_text())
    if (integrity.get('repo'), integrity.get('revision')) != (repo, revision):
        raise ValueError(f'Checkpoint identity is not pinned official {repo}@{revision}')
    index = folder / 'model.safetensors.index.json'
    weights = sorted(set(json.loads(index.read_text())['weight_map'].values())) if index.exists() else ['model.safetensors']
    for filename in weights:
        if not (folder / filename).is_file():
            raise FileNotFoundError(folder / filename)
        expected = integrity.get('sha256', {}).get(filename)
        if not expected:
            raise ValueError('Missing pinned official weight digest: ' + filename)
        if args.verify_weights and sha256(folder / filename) != expected:
            raise ValueError('Official weight SHA256 mismatch: ' + filename)
    config = json.loads((folder / 'config.json').read_text())
    preprocessor = json.loads((folder / 'preprocessor_config.json').read_text())
    if config.get('vision_config', {}).get('patch_size') != args.spec['patch_size'] or preprocessor.get('patch_size') != args.spec['patch_size']:
        raise ValueError('Visual patch size differs from this pinned family specification')
    names = required[:-1] + (['model.safetensors.index.json'] if index.exists() else [])
    names += [n for n in ('generation_config.json', 'chat_template.json', 'chat_template.jinja', 'merges.txt', 'vocab.json', 'video_preprocessor_config.json')
              if (folder / n).is_file()]
    hashes = {n: sha256(folder / n) for n in names}
    for name, actual in hashes.items():
        expected = integrity.get('sha256', {}).get(name)
        if expected is not None and expected != actual:
            raise ValueError('Pinned processor/config asset SHA256 mismatch: ' + name)
    return dict(repo=repo, revision=revision, pinned_integrity=integrity,
                metadata_sha256=hashes, weight_names=weights,
                weight_hash_check='fresh full file SHA256 checked' if args.verify_weights else 'pinned official digests recorded; fresh weight read not requested')


def make_plans(args):
    import torch
    from datasets.rgbt_grounding import split_path
    plans, annotations = [], {}
    for dataset in args.datasets:
        for split in args.splits:
            annotation = portable_file(split_path(args.split_root, dataset, split), ROOT)
            records = torch.load(annotation, map_location='cpu', weights_only=False)
            total = len(records)
            selected = records[:args.limit] if args.limit else records
            for index, record in enumerate(selected):
                if len(record) < 4 or not str(record[3]).strip():
                    raise ValueError(f'Empty/malformed referring expression: {dataset}/{split}:{index}')
                sample_identity(record, index, args.modality)
                image_path(args.data_root, str(record[0]), args.modality, ROOT)
            annotations[dataset + '/' + split] = dict(sha256=sha256(annotation), full_split_n=total,
                                                       evaluated_n=len(selected))
            plans.append((dataset, split, selected, total))
    print(f'Preflight: {len(plans)} splits, {sum(len(p[2]) for p in plans)} expressions, modality={args.modality}', flush=True)
    return plans, annotations


def messages_for(image, expression, prompt_template=PROMPT):
    # An original-size PIL image goes directly to the author's model-card route.
    # No qwen_vl_utils process_vision_info call and no preliminary resize.
    return [dict(role='user', content=[dict(type='image', image=image),
                                      dict(type='text', text=prompt_template.format(ref_sentence=expression))])]


def processor_inputs(processor, image, expression, prompt_template=PROMPT, chat_template_kwargs=None):
    messages = messages_for(image, expression, prompt_template)
    kwargs = chat_template_kwargs or {}
    rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                          return_dict=True, return_tensors='pt', **kwargs)
    return inputs, rendered


def processor_snapshot(processor):
    return jsonable(dict(processor_class=type(processor).__name__,
                         image_processor_class=type(processor.image_processor).__name__,
                         image_processor=processor.image_processor.to_dict(),
                         chat_template=processor.chat_template,
                         tokenizer_class=type(processor.tokenizer).__name__,
                         tokenizer_special_tokens=processor.tokenizer.special_tokens_map))


def make_protocol(args, model_info, annotations, processor):
    sources = ['scripts/evaluate_qwen.py', 'scripts/qwen_rec_io.py',
               'scripts/qwen_rec_bootstrap.py', 'scripts/custom_tasks/qwen_rec_common.sh', 'scripts/rec_paths.py',
               'datasets/rgbt_grounding.py']
    if args.spec['native_processor_defaults']:
        sources.append('scripts/qwen35_rec_adapter.py')
    return dict(schema='qwen-single-target-rec-v4', family=args.family, model=model_info,
                size=args.size, modality=args.modality, annotations=annotations,
                datasets=args.datasets, splits=args.splits, limit=args.limit,
                input_pixels='original RGB, no external resize/padding' if args.modality == 'RGB'
                    else 'original stored uint8 thermal first channel repeat3, lossless in-memory PIL, no external resize/padding',
                preprocessing='AutoProcessor.apply_chat_template(messages, tokenize=True, return_dict=True, return_tensors=pt); native defaults; no qwen_vl_utils preliminary resize',
                processor=processor_snapshot(processor), prompt=args.spec['prompt'],
                prompt_source=dict(description=args.spec['prompt_source'], date='2026-11-14', type='project single-target REC adaptation'),
                author_prompt_source=dict(url=args.spec['author_prompt_source'], role='background interface evidence; not the prompt used in this run'),
                task_template=TASK_PROMPT,
                task_adaptation=dict(source_url=QWEN3_AUTHOR_PROMPT_SOURCE, author_task=AUTHOR_REC_TASK,
                    selected_task=TASK_PROMPT, type='single-target adaptation, not verbatim official REC',
                    changes='every object -> the object; expression placeholder renamed ref_sentence without changing its value'),
                output_format_policy='JSON requested in selected task; no additional JSON-schema sentence; benchmark decoder accepts bbox_2d or bbox for all families, with flat or singleton coordinate list',
                coordinate_clause=None, coordinate_instruction_in_prompt=False, coordinate_source=args.spec['coordinate_source'],
                coordinate_provenance=args.spec['coordinate_provenance'],
                prompt_policy='shared single-target task across Qwen families; coordinate unit is metadata/parser only, never appended to user prompt; ref_sentence expression preserved verbatim',
                single_box_policy=SINGLE_BOX_POLICY, native_coordinate_system=args.spec['coordinate_system'],
                processor_implementation='native checkpoint processor defaults' if args.spec['native_processor_defaults'] else 'use_fast=False; pinned checkpoint slow processor class',
                chat_template_kwargs=args.spec['chat_template_kwargs'],
                expected_native_json=dict(type='object or array containing exactly one explicit bbox_2d or bbox field; flat or singleton coordinate list',
                                          bbox_2d='four finite JSON numbers [x1,y1,x2,y2] with positive area; bool/string forbidden; bounds from explicit native_coordinate_system',
                                          label='optional; never used for selecting a box'),
                precision='native checkpoint dtype auto (BF16); no model-wide dtype cast' if args.spec['native_processor_defaults'] else 'torch.bfloat16, no quantization, single GPU full replica',
                generation=dict(do_sample=False, num_beams=1, max_new_tokens=256, use_cache=True),
                generation_note='fixed benchmark decoding, not claimed mandated by author REC prompt reply',
                seed=args.seed, attention_implementation='sdpa',
                iou='continuous xyxy float32, >=0.5 and >=0.7; invalid/multibox is miss',
                source_sha256={name: sha256(ROOT / name) for name in sources},
                runtime_versions={name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'accelerate', 'Pillow')})


def validate_cached(rows, records, modality, path, prompt_template=PROMPT, coordinate_system="normalized_0_1000_original_image"):
    if len(rows) > len(records):
        raise ValueError('Too many cached rows: ' + str(path))
    for index, row in enumerate(rows):
        identity = sample_identity(records[index], index, modality)
        if any(row.get(key) != value for key, value in identity.items()):
            raise ValueError(f'Resume identity mismatch: {path}:{index}')
        phrase = identity['caption']
        if row.get('prompt') != prompt_template.format(ref_sentence=phrase):
            raise ValueError(f'Resume prompt mismatch: {path}:{index}')
        geometry=row.get('input_geometry',{})
        decoded = decode_single_box(row['response'], row['width'], row['height'], coordinate_system, geometry.get('model_input_width'), geometry.get('model_input_height'))
        if row.get('truncated'):
            decoded.update(pred_xyxy=None, parse_error='generation_length_limit')
        if decoded.get('pred_xyxy') != row.get('pred_xyxy') or decoded.get('parse_error') != row.get('parse_error'):
            raise ValueError(f'Resume parser mismatch: {path}:{index}')
        current_iou = box_iou(decoded.get('pred_xyxy'), identity['gt_xyxy'])
        if abs(current_iou - row.get('iou', -1)) > 1e-6:
            raise ValueError(f'Resume metric mismatch: {path}:{index}')


def metrics_for(rows, total, prediction_file):
    values = [box_iou(row.get('pred_xyxy'), row['gt_xyxy']) for row in rows]
    n = len(rows)
    return dict(n=n, full_split_n=total, complete=n == total,
                correct50=sum(v >= .5 for v in values), correct70=sum(v >= .7 for v in values),
                acc50=sum(v >= .5 for v in values) / max(n, 1),
                acc70=sum(v >= .7 for v in values) / max(n, 1),
                mean_iou=sum(values) / max(n, 1), invalid=sum(row.get('pred_xyxy') is None for row in rows),
                parse_errors=dict(Counter(row['parse_error'] for row in rows if row.get('parse_error'))),
                prediction_file=str(prediction_file.relative_to(ROOT)))


def main(argv=None):
    args = cli(argv)
    model_info = check_model(args)
    plans, annotations = make_plans(args)
    import torch
    import transformers
    from transformers import AutoProcessor
    if args.spec['native_processor_defaults']:
        from qwen35_rec_adapter import load_processor
        processor = load_processor(args.model)
    else:
        processor = AutoProcessor.from_pretrained(str(args.model), local_files_only=True, use_fast=False)
    protocol = make_protocol(args, model_info, annotations, processor)
    if args.check_only:
        print(json.dumps(dict(check_only=True, model=model_info['repo'], size=args.size,
                              patch_size=processor.image_processor.patch_size,
                              source_sha256=protocol['source_sha256'], output=str(args.output)), indent=2), flush=True)
        return
    prior = args.output.exists() and any(p.name != '.writer.lock' for p in args.output.iterdir())
    if prior and not args.resume:
        raise FileExistsError(f'Output exists; explicit --resume required: {args.output}')
    with writer_lock(args.output):
        protocol_path = args.output / 'protocol.json'
        if protocol_path.exists():
            old = json.loads(protocol_path.read_text())
            differences = [key for key in set(old) | set(protocol) if old.get(key) != protocol.get(key)]
            if differences:
                raise ValueError('Protocol mismatch; history preserved; changed fields: ' + ', '.join(sorted(differences)))
        else:
            if any(args.output.rglob('*_predictions.jsonl')):
                raise ValueError('Predictions without protocol; refuse to adopt')
            atomic_json(protocol_path, protocol)
        cached, pending = {}, False
        for dataset, split, records, _ in plans:
            prediction_file = args.output / dataset / (split + '_predictions.jsonl')
            rows = read_rows(prediction_file, repair_torn_tail=True)
            validate_cached(rows, records, args.modality, prediction_file,args.spec['prompt'],args.spec['coordinate_system'])
            cached[dataset, split] = rows
            pending |= len(rows) < len(records)
        if pending:
            if not args.device.startswith('cuda') or not torch.cuda.is_available():
                raise RuntimeError('GPU inference requires CUDA; use --check-only for CPU validation')
            torch.cuda.set_device(torch.device(args.device))
            if args.max_memory_gib is not None:
                total = torch.cuda.get_device_properties(torch.device(args.device)).total_memory
                torch.cuda.set_per_process_memory_fraction(min(args.max_memory_gib * 1024**3 / total, 1), torch.device(args.device))
            random.seed(args.seed)
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)
            if args.spec['native_processor_defaults']:
                from qwen35_rec_adapter import load_model
                model, loading = load_model(args.model, args.device)
            else:
                model_class = getattr(transformers, args.spec['model_class'])
                model, loading = model_class.from_pretrained(
                    str(args.model), torch_dtype=torch.bfloat16, attn_implementation='sdpa',
                    device_map={'': args.device}, local_files_only=True, output_loading_info=True)
            bad = {k: loading.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs') if loading.get(k)}
            if bad:
                raise RuntimeError('Strict checkpoint loading failed: ' + json.dumps(bad))
            model.eval().requires_grad_(False)
            atomic_json(args.output / 'loading_verification.json', dict(loading_info=loading,
                parameter_count=sum(p.numel() for p in model.parameters()), dtype=str(model.dtype),
                attention='sdpa', model=model_info['repo'], revision=model_info['revision']))
            print('Strict official checkpoint restored; direct native processor; strict single-box adapter', flush=True)
        else:
            print('All requested cached samples validated; no model loaded', flush=True)
        metrics = {}
        for dataset, split, records, total in plans:
            rows = cached[dataset, split]
            prediction_file = args.output / dataset / (split + '_predictions.jsonl')
            prediction_file.parent.mkdir(parents=True, exist_ok=True)
            print(f'{dataset}/{split}: resuming {len(rows)}/{len(records)}', flush=True)
            started = time.perf_counter()
            with prediction_file.open('a', encoding='utf-8') as stream:
                for index in range(len(rows), len(records)):
                    record = records[index]
                    identity = sample_identity(record, index, args.modality)
                    image, pixel_hash = load_image(image_path(args.data_root, identity['filename'], args.modality, ROOT), args.modality)
                    width, height = image.size
                    phrase = identity['caption']
                    inputs, rendered = processor_inputs(processor, image, phrase,args.spec['prompt'],args.spec['chat_template_kwargs'])
                    grid = inputs.get('image_grid_thw')
                    input_geometry = dict(model_input_width=int(grid[0,2])*processor.image_processor.patch_size,
                        model_input_height=int(grid[0,1])*processor.image_processor.patch_size, original_size=[width, height],
                        image_grid_thw=grid.tolist() if grid is not None else None,
                        pixel_values_shape=list(inputs['pixel_values'].shape), input_tokens=int(inputs['input_ids'].shape[-1]))
                    inputs = inputs.to(args.device)
                    with torch.inference_mode():
                        output = model.generate(**inputs, do_sample=False, num_beams=1,
                                                max_new_tokens=256, use_cache=True)
                    generated_ids = output[:, inputs.input_ids.shape[1]:]
                    response = processor.batch_decode(generated_ids,
                        skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
                    parsed = decode_single_box(response, width, height,args.spec['coordinate_system'],input_geometry['model_input_width'],input_geometry['model_input_height'])
                    truncated = generated_ids.shape[1] >= 256
                    if truncated:
                        parsed.update(pred_xyxy=None, parse_error='generation_length_limit')
                    row = dict(**identity, width=width, height=height,
                        input_pixels_sha256=pixel_hash, prompt=args.spec['prompt'].format(ref_sentence=phrase),
                        actual_chat_prompt=rendered, chat_messages=[dict(role='user', content=[
                            dict(type='image', original_size=[width, height], pixels_sha256=pixel_hash),
                            dict(type='text', text=args.spec['prompt'].format(ref_sentence=phrase))])],
                        response=response, **parsed,
                        output_tokens=int(generated_ids.shape[1]), truncated=truncated,
                        coordinate_provenance=args.spec['coordinate_provenance'],
                        iou=box_iou(parsed.get('pred_xyxy'), identity['gt_xyxy']), input_geometry=input_geometry)
                    append_row(stream, row)
                    rows.append(row)
                    if len(rows) % 20 == 0 or len(rows) == len(records):
                        interim = metrics_for(rows, total, prediction_file)
                        print(f'{dataset}/{split} {len(rows)}/{len(records)} Acc50={100*interim["acc50"]:.2f} Acc70={100*interim["acc70"]:.2f} invalid={interim["invalid"]} elapsed={time.perf_counter()-started:.1f}s', flush=True)
            metrics.setdefault(dataset, {})[split] = metrics_for(rows, total, prediction_file)
            atomic_json(args.output / 'metrics.json', metrics)
        print('Completed requested scope: ' + str(args.output / 'metrics.json'), flush=True)


if __name__ == '__main__':
    def stop(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop)
    main()
