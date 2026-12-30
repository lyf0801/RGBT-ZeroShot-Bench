#!/usr/bin/env python3
"""Eight GPU TreeVGR REC: global sample index modulo eight in EVERY split.

Each GPU runs an independent model replica; no gradient/DDP collectives are
needed for inference. The global sample index, expression, and deterministic
per-sample seed remain identical to the single-GPU evaluator.
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
from evaluate_treevgr_rec import (DATASETS, SPLITS, atomic_json, cached_rows,
                                 gt, identity, sha, seed_for)
from treevgr_rec_policy import (SYSTEM_PROMPT, TASK_TEMPLATE, SELECTION,
                                parse_first_final_box, task_prompt)
from verify_mllm_zero_shot import box_iou_float32

WORLD_SIZE = 8
EVALUATOR = ROOT / 'scripts/evaluate_treevgr_rec.py'
SOURCE_NAMES = ('run_treevgr_parallel_zenith.py', 'evaluate_treevgr_rec.py',
                'treevgr_rec_policy.py', 'treevgr_rec_runtime.py')


def selected_devices(requested, visible=None):
    """Resolve logical requested indices within scheduler-visible GPU tokens."""
    indices = [int(part.strip()) for part in requested.split(',') if part.strip()]
    if len(indices) != WORLD_SIZE or len(set(indices)) != WORLD_SIZE or min(indices) < 0:
        raise ValueError('Exactly eight distinct nonnegative logical GPU indices are required')
    if visible is not None:
        tokens = [part.strip() for part in visible.split(',') if part.strip()]
        if not tokens or tokens == ['-1']:
            raise ValueError('CUDA_VISIBLE_DEVICES contains no allocated GPUs')
        if len(set(tokens)) != len(tokens):
            raise ValueError('Duplicate CUDA_VISIBLE_DEVICES tokens are not allowed')
        if max(indices) >= len(tokens):
            raise ValueError('Requested logical GPU index exceeds scheduler allocation')
        return [tokens[index] for index in indices]
    return [str(index) for index in indices]


def base_command(args):
    command = [sys.executable, '-u', str(EVALUATOR), '--modality', args.modality,
               '--data-root', str(args.data_root), '--split-root', str(args.split_root),
               '--datasets', *args.datasets, '--splits', *args.splits,
               '--world-size', str(WORLD_SIZE), '--device', 'cuda:0', '--resume']
    if args.limit is not None:
        command += ['--limit', str(args.limit)]
    return command


def _close_enough(first, second, tolerance=1e-6):
    if first is None or second is None:
        return first is None and second is None
    return (isinstance(first, (list, tuple)) and len(first) == len(second)
            and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                    and math.isfinite(x) and abs(x-y) <= tolerance
                    for x, y in zip(first, second)))


def _strict_rows(path):
    if not path.is_file():
        raise FileNotFoundError('Missing worker predictions: '+str(path))
    return cached_rows(path)


def merge_shards(output, modality, split_root, datasets, splits, limit=None):
    """Validate ALL shards before promoting any merged predictions/metrics.

    Recompute IoU for audit only. Never select or modify a model prediction
    using the GT box. Raw worker records are written verbatim in global order.
    """
    import torch
    from datasets.rgbt_grounding import split_path
    output = Path(output).resolve()
    protocols = []
    worker_completions = {}
    rank_counts = [0 for _ in range(WORLD_SIZE)]
    for rank in range(WORLD_SIZE):
        protocol_path = output / 'shards' / f'rank_{rank}' / 'protocol.json'
        protocol = json.loads(protocol_path.read_text())
        if protocol.get('rank') != rank or protocol.get('world_size') != WORLD_SIZE:
            raise ValueError('Worker protocol rank/world_size mismatch: '+str(protocol_path))
        if protocol.get('modality') != modality:
            raise ValueError('Worker modality mismatch')
        if protocol.get('datasets') != list(datasets) or protocol.get('splits') != list(splits):
            raise ValueError('Worker datasets/splits mismatch')
        if protocol.get('limit') != limit:
            raise ValueError('Worker global diagnostic limit mismatch')
        if protocol.get('system_prompt') != SYSTEM_PROMPT or protocol.get('task_template') != TASK_TEMPLATE:
            raise ValueError('Worker actual prompt protocol mismatch')
        if protocol.get('single_box_policy') != SELECTION:
            raise ValueError('Worker box selection protocol mismatch')
        official_hash = protocol.get('official_source_sha256')
        if official_hash is not None and official_hash != sha(ROOT/'vendor/TreeVGR/inference_treebench.py'):
            raise ValueError('Author source changed before merge')
        for name, expected_sha in protocol.get('source_sha256', {}).items():
            if sha(ROOT / 'scripts' / name) != expected_sha:
                raise ValueError('Worker source changed before merge: '+name)
        if not protocol.get('source_sha256'):
            raise ValueError('Worker source hashes missing')
        if limit is None:
            completion_path = protocol_path.parent / 'complete.json'
            completion = json.loads(completion_path.read_text())
            if (completion.get('complete') is not True or completion.get('protocol_sha256') != sha(protocol_path)
                    or completion.get('world_size') != WORLD_SIZE or completion.get('rank') != rank):
                raise ValueError('Worker did not record a completed matching protocol')
            worker_completions[rank] = completion
        protocols.append(protocol)
    shared = {key: value for key, value in protocols[0].items() if key != 'rank'}
    for rank, protocol in enumerate(protocols[1:], 1):
        if {key: value for key, value in protocol.items() if key != 'rank'} != shared:
            raise ValueError(f'Worker {rank} protocol differs from worker zero')
    metrics = {}
    total_records = 0
    full_records = 0
    source_manifests = []
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.merge_stage_', dir=output) as temp:
        stage = Path(temp)
        for ds in datasets:
            for split in splits:
                annotation = split_path(Path(split_root), ds, split)
                key = f'{ds}/{split}'
                if sha(annotation) != shared.get('annotations_sha256', {}).get(key):
                    raise ValueError('Annotation changed before merge: '+key)
                original_records = torch.load(annotation, map_location='cpu', weights_only=False)
                records = original_records if limit is None else original_records[:limit]
                rows = []
                for rank in range(WORLD_SIZE):
                    path = output / 'shards' / f'rank_{rank}' / ds / f'{split}_predictions.jsonl'
                    part = _strict_rows(path)
                    expected_indices = list(range(rank, len(records), WORLD_SIZE))
                    actual_indices = [row.get('index') for row in part]
                    if any(isinstance(index, bool) or not isinstance(index, int) for index in actual_indices):
                        raise ValueError('Nonnumeric global index: '+str(path))
                    if actual_indices != expected_indices:
                        raise ValueError(f'Modulo ownership/count/order mismatch: {path}; expected {len(expected_indices)} rows, got {len(part)}')
                    source_manifests.append(dict(path=str(path.relative_to(output)), sha256=sha(path), rows=len(part)))
                    rank_counts[rank] += len(part)
                    rows.extend(part)
                rows.sort(key=lambda row: row['index'])
                if len(rows) != len(records) or [row['index'] for row in rows] != list(range(len(records))):
                    raise ValueError('Incomplete or duplicate merged global indices: '+key)
                c50 = c70 = invalid = 0
                sum_iou = 0.0
                for index, (row, record) in enumerate(zip(rows, records)):
                    expected = identity(record, index, modality)
                    if any(row.get(k) != value for k, value in expected.items()):
                        raise ValueError(f'Prediction/annotation identity mismatch: {key}:{index}')
                    if row.get('query') != task_prompt(expected['caption']):
                        raise ValueError(f'Actual task mismatch: {key}:{index}')
                    rendered = row.get('rendered_chat_prompt')
                    if (not isinstance(rendered, str) or SYSTEM_PROMPT not in rendered
                            or row['query'] not in rendered or not rendered.endswith('<think>')):
                        raise ValueError(f'Actual rendered author-system/task/prefill mismatch: {key}:{index}')
                    if row.get('sample_seed') != seed_for('treevgr', ds, split, index, expected['caption']):
                        raise ValueError(f'Seed/global index mismatch: {key}:{index}')
                    original_size, processed_size = row.get('original_size'), row.get('processed_size')
                    if (not isinstance(original_size, list) or len(original_size) != 2
                            or not isinstance(processed_size, list) or len(processed_size) != 2):
                        raise ValueError(f'Missing image geometry: {key}:{index}')
                    decoded = parse_first_final_box(row.get('response'), *original_size, *processed_size)
                    if not _close_enough(row.get('pred_xyxy'), decoded['pred_xyxy']):
                        raise ValueError(f'Raw response/decoded prediction mismatch: {key}:{index}')
                    if row.get('parse_error') != decoded['parse_error']:
                        raise ValueError(f'Raw response/parse status mismatch: {key}:{index}')
                    value = box_iou_float32(row['pred_xyxy'], expected['gt_xyxy']) if row['pred_xyxy'] is not None else 0.0
                    saved = row.get('iou')
                    if not isinstance(saved, (int, float)) or not math.isfinite(saved) or abs(saved-value) > 1e-6:
                        raise ValueError(f'Independent IoU mismatch: {key}:{index}')
                    c50 += value >= .5
                    c70 += value >= .7
                    invalid += row['pred_xyxy'] is None
                    sum_iou += value
                staged = stage / ds / f'{split}_predictions.jsonl'
                staged.parent.mkdir(parents=True, exist_ok=True)
                with staged.open('w', encoding='utf8') as stream:
                    for row in rows:
                        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
                    stream.flush()
                    os.fsync(stream.fileno())
                n = len(rows)
                target = output / ds / staged.name
                metrics.setdefault(ds, {})[split] = dict(n=n, expected_n=len(records),
                    full_split_n=len(original_records), complete=n == len(original_records),
                    correct50=c50, correct70=c70, invalid=invalid, acc50=c50/max(n, 1),
                    acc70=c70/max(n, 1), mean_iou=sum_iou/max(n, 1),
                    prediction_file=str(target.relative_to(ROOT)))
                total_records += n
                full_records += len(original_records)
        if limit is None:
            for rank, completion in worker_completions.items():
                if completion.get('records') != rank_counts[rank]:
                    raise ValueError(f'Worker {rank} completion count differs from validated rows')
        # All splits and all eight shards have now passed; no partial run can be promoted.
        for path in sorted(stage.rglob('*_predictions.jsonl')):
            target = output / path.relative_to(stage)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(path, target)
        merged_protocol = dict(shared, rank=None, parallel_workers=WORLD_SIZE,
            runner_sha256=sha(Path(__file__)), merge_policy='sort by global sample index; exact index%8 coverage; independent parser and IoU validation',
            worker_protocols_sha256=[sha(output/'shards'/f'rank_{rank}'/'protocol.json') for rank in range(WORLD_SIZE)])
        atomic_json(output/'protocol.json', merged_protocol)
        atomic_json(output/'metrics.json', metrics)
        atomic_json(output/'merge_manifest.json', dict(records=total_records, source_files=source_manifests,
                    protocol_sha256=sha(output/'protocol.json')))
        if limit is None:
            atomic_json(output/'complete.json', dict(complete=True, records=total_records,
                        expected_records=full_records, world_size=WORLD_SIZE,
                        protocol_sha256=sha(output/'protocol.json')))
        print(f'Merged {len(datasets)*len(splits)} splits, {total_records} expressions; metrics={output / "metrics.json"}', flush=True)
    return metrics


class LogForwarder:
    """Forward only complete log lines, preserving UTF-8 fragments and offsets."""
    def __init__(self, paths):
        self.paths = paths
        self.offsets = [path.stat().st_size if path.exists() else 0 for path in paths]
        self.pending = [b'' for _ in paths]

    def drain(self, final=False):
        for rank, path in enumerate(self.paths):
            if not path.exists():
                continue
            with path.open('rb') as stream:
                stream.seek(self.offsets[rank])
                chunk = stream.read()
                self.offsets[rank] = stream.tell()
            data = self.pending[rank]+chunk
            lines = data.split(b'\n')
            self.pending[rank] = lines.pop()
            if final and self.pending[rank]:
                lines.append(self.pending[rank])
                self.pending[rank] = b''
            for line in lines:
                if line.strip():
                    print(f'[GPU{rank}] '+line.decode('utf8', errors='replace').rstrip('\r'), flush=True)


def stop_children(processes):
    """Terminate only process groups created by this runner and reap them all."""
    for process in processes:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic()+15
    for process in processes:
        try:
            process.wait(timeout=max(0.1, deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modality', choices=('RGB', 'T'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--data-root', type=Path, default=ROOT.parent/'dataset_and_pretrain_model/datasets/VG/image_data')
    parser.add_argument('--split-root', type=Path, default=ROOT.parent/'dataset_and_pretrain_model/datasets/VG/ref_data_shuffled')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    parser.add_argument('--limit', type=int)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--merge-only', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Accepted for canonical wrapper compatibility; all worker restarts validate existing protocols')
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive')
    if len(set(args.datasets)) != len(args.datasets) or len(set(args.splits)) != len(args.splits):
        parser.error('Duplicate datasets/splits are forbidden')
    allowed = ROOT/('runs/custom_official_rgb' if args.modality == 'RGB' else 'runs/custom_official_t')/'treevgr'
    args.output = args.output.absolute()
    if not args.output.resolve().is_relative_to(allowed.resolve()):
        parser.error('TreeVGR output must be inside '+str(allowed))
    if args.limit is not None and args.output.name == 'full':
        parser.error('A limited diagnostic must not use the production full directory')
    if args.check_only and args.merge_only:
        parser.error('--check-only and --merge-only are mutually exclusive')
    command = base_command(args)
    if args.check_only:
        # An input-file preflight is CPU-only and must not claim eight real GPUs were checked.
        subprocess.run(command+['--rank', '0', '--output', str(args.output/'shards/rank_0'), '--check-only'], check=True)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output/'.parallel_writer.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError('Another TreeVGR parallel runner owns this output') from error
    if args.merge_only:
        merge_shards(args.output, args.modality, args.split_root, args.datasets, args.splits, args.limit)
        return
    import torch
    tokens = selected_devices(args.gpus, os.environ.get('CUDA_VISIBLE_DEVICES'))
    count = torch.cuda.device_count()
    logical_indices = [int(x.strip()) for x in args.gpus.split(',') if x.strip()]
    if count < WORLD_SIZE or max(logical_indices) >= count:
        raise RuntimeError(f'Eight allocated GPUs are required; torch sees {count}, requested {args.gpus}')
    config = dict(version='treevgr-index-mod8-20261114-v1', world_size=WORLD_SIZE,
        modality=args.modality, data_root=str(args.data_root.absolute()),
        split_root=str(args.split_root.absolute()), datasets=args.datasets,
        splits=args.splits, limit=args.limit, partition='global index % 8 == rank inside every split',
        source_sha256={name: sha(ROOT/'scripts'/name) for name in SOURCE_NAMES})
    config_path = args.output/'parallel_config.json'
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError('Parallel configuration/source changed; do not mix incompatible output')
    elif any(path.name != '.parallel_writer.lock' for path in args.output.iterdir()):
        raise ValueError('Nonempty output without matching parallel configuration; retire legacy files first')
    else:
        atomic_json(config_path, config)
    atomic_json(args.output/'latest_launch.json', dict(time_unix=time.time(), parent_pid=os.getpid(),
        scheduler_cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        requested_logical_indices=logical_indices, resolved_cuda_tokens=tokens))
    processes, streams = [], []
    logs = [args.output/f'worker_{rank}.log' for rank in range(WORLD_SIZE)]
    forwarder = LogForwarder(logs)
    old_handlers = {}
    def interrupted(signum, _frame):
        raise KeyboardInterrupt(f'received signal {signum}')
    for signum in (signal.SIGTERM, signal.SIGINT):
        old_handlers[signum] = signal.signal(signum, interrupted)
    try:
        for rank, token in enumerate(tokens):
            shard = args.output/'shards'/f'rank_{rank}'
            worker_command = command+['--rank', str(rank), '--output', str(shard)]
            environment = os.environ.copy()
            environment['CUDA_VISIBLE_DEVICES'] = token
            environment['PYTHONUNBUFFERED'] = '1'
            environment['TMPDIR'] = str(ROOT/'runs/task_tmp/treevgr_mod8'/args.modality.lower()/f'rank_{rank}')
            Path(environment['TMPDIR']).mkdir(parents=True, exist_ok=True)
            environment['TMP'] = environment['TEMP'] = environment['TMPDIR']
            stream = logs[rank].open('a', encoding='utf8')
            streams.append(stream)
            process = subprocess.Popen(worker_command, stdout=stream, stderr=subprocess.STDOUT,
                                       env=environment, start_new_session=True)
            processes.append(process)
            print(f'worker={rank} global_index%8={rank} gpu_token={token} pid={process.pid} log={logs[rank]}', flush=True)
        last_heartbeat = time.monotonic()
        while any(process.poll() is None for process in processes):
            forwarder.drain()
            failures = [(rank, process.returncode) for rank, process in enumerate(processes)
                        if process.poll() not in (None, 0)]
            if failures:
                raise RuntimeError(f'Worker failed: {failures}; sibling workers will stop. Rerun the same command to resume validated shards.')
            if time.monotonic()-last_heartbeat >= 30:
                print('Worker heartbeat: '+', '.join(f'GPU{rank}='+('running' if process.poll() is None else str(process.returncode))
                                                   for rank, process in enumerate(processes)), flush=True)
                last_heartbeat = time.monotonic()
            time.sleep(1)
        forwarder.drain(final=True)
        failures = [(rank, process.returncode) for rank, process in enumerate(processes) if process.returncode != 0]
        if failures:
            raise RuntimeError(f'Worker failed: {failures}; no partial merge performed')
        merge_shards(args.output, args.modality, args.split_root, args.datasets, args.splits, args.limit)
    finally:
        stop_children(processes)
        forwarder.drain(final=True)
        for stream in streams:
            stream.close()
        for signum, handler in old_handlers.items():
            signal.signal(signum, handler)


if __name__ == '__main__':
    main()
