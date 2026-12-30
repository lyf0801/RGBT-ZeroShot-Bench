#!/usr/bin/env python3
"""Eight frozen EGM-8B replicas: RGB-T inference, sample index modulo eight per split.

A stdlib controller for one eight-GPU node or torchrun's eight per-GPU
invocations. No weight synchronization or gradient computation is required.
"""
import argparse
import dataclasses
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with tmp.open('w', encoding='utf8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return None


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def acquire_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open('a')
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise RuntimeError(f'Another RGB-T writer/controller holds {path}') from None
    return handle


def lock_is_held(path):
    handle = Path(path).open('a')
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        handle.close()
    return False


def env_int(env, name):
    value = env.get(name)
    if value in (None, ''):
        return None
    if not re.fullmatch(r'[0-9]+', value):
        raise ValueError(f'{name} must be a nonnegative integer; got {value!r}')
    return int(value)


def agreed_value(label, values):
    chosen = [(name, value) for name, value in values if value is not None]
    if len({value for _, value in chosen}) > 1:
        raise ValueError(f'Conflicting {label}: {chosen}')
    return chosen[0][1] if chosen else None


def visible_gpu_count(env=None):
    env = os.environ if env is None else env
    visible = env.get('CUDA_VISIBLE_DEVICES')
    if visible is not None:
        tokens = [x.strip() for x in visible.split(',') if x.strip()]
        return 0 if tokens in ([], ['-1']) else len(tokens)
    result = subprocess.run(['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'],
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode:
        raise RuntimeError('Cannot determine scheduler-visible GPUs: ' + result.stderr.strip())
    return len([x for x in result.stdout.splitlines() if x.strip()])


@dataclasses.dataclass(frozen=True)
class Layout:
    mode: str
    nodes: int
    gpus_per_node: int
    participants: int
    participant_rank: object
    workers: tuple
    source: str


def detect_layout(args, env=None, gpu_count=None):
    env = os.environ if env is None else env
    world, rank = env_int(env, 'WORLD_SIZE'), env_int(env, 'RANK')
    local_world, local_rank = env_int(env, 'LOCAL_WORLD_SIZE'), env_int(env, 'LOCAL_RANK')
    mlp_nodes, mlp_gpus = env_int(env, 'MLP_WORKER_NUM'), env_int(env, 'MLP_WORKER_GPU')
    mlp_rank = env_int(env, 'MLP_ROLE_INDEX')
    agreed_value('node count', [('required', 1), ('--nodes', args.nodes), ('MLP_WORKER_NUM', mlp_nodes)])
    agreed_value('GPUs per node', [('required', 8), ('--gpus-per-node', args.gpus_per_node), ('MLP_WORKER_GPU', mlp_gpus)])
    if mlp_rank not in (None, 0) or args.node_rank not in ('auto', '0'):
        raise ValueError('EGM-8B RGB-T supports one node only; node rank must be zero')
    per_gpu = all(v is not None for v in (world, rank, local_world, local_rank)) and world == 8 and local_world == 8
    if per_gpu:
        if world != 8 or local_world != 8 or rank != local_rank or not 0 <= rank < 8:
            raise ValueError('Use one node with WORLD_SIZE=LOCAL_WORLD_SIZE=8 and RANK=LOCAL_RANK')
        available = gpu_count
        if available is None:
            visible = env.get('CUDA_VISIBLE_DEVICES')
            available = len([x for x in visible.split(',') if x.strip()]) if visible is not None else 8
        if available == 1:
            device = 0
        elif available >= 8:
            device = local_rank
        else:
            raise ValueError(f'torchrun sees {available} GPUs; expected one isolated GPU or eight visible GPUs')
        return Layout('per_gpu', 1, 8, 8, rank, ((rank, device),), 'torchrun')
    if world not in (None, 1):
        node_entry = world == 8 and local_rank is None and (mlp_nodes, mlp_gpus, mlp_rank) == (1, 8, 0)
        if not node_entry:
            raise ValueError('Incomplete per-GPU environment; need torchrun ranks or one-node MLP binding')
    if rank not in (None, 0) or local_rank not in (None, 0) or local_world not in (None, 1):
        raise ValueError('Incomplete rank environment cannot identify a single node controller safely')
    if any(env.get(x) for x in ('MLP_MPI_NP', 'OMPI_COMM_WORLD_SIZE', 'PMI_SIZE')):
        raise ValueError('MPI entry semantics are unsupported; select platform PyTorchDDP')
    return Layout('per_node', 1, 8, 1, 0, tuple((i, i) for i in range(8)),
                  'MLP' if mlp_nodes is not None or mlp_gpus is not None else 'single-node default')


def group_identifier(env):
    for key in ('EGM_RGBT_RUN_GROUP', 'MLP_JOB_ID', 'MLP_TASK_ID', 'MLP_JOB_NAME', 'JOB_ID', 'TORCHELASTIC_RUN_ID'):
        value = env.get(key)
        if value and value not in ('none', 'None'):
            return key + '=' + value
    host = env.get('HOSTNAME', socket.gethostname())
    match = re.match(r'^(.*)-(?:worker|master|chief)-[0-9]+(?:\..*)?$', host)
    return 'hostname-job=' + match.group(1) if match else 'manual'


class Session:
    def __init__(self, output, layout, config_hash, args, env):
        self.root = Path(output)
        self.state = self.root / '.parallel_nodes'
        self.state.mkdir(exist_ok=True)
        self.layout, self.config_hash, self.args = layout, config_hash, args
        self.group = group_identifier(env)
        self.handles = []
        choices = range(layout.participants) if layout.participant_rank is None else [layout.participant_rank]
        self.rank = None
        for slot in choices:
            try:
                handle = acquire_lock(self.state / f'participant_{slot}.lock')
            except RuntimeError:
                continue
            self.rank = slot
            self.handles.append(handle)
            break
        if self.rank is None:
            raise RuntimeError('Participant slots occupied; do not submit a duplicate job into this output')
        self.token, self.registered_at = uuid.uuid4().hex, time.time()
        self.path = self.state / f'participant_{self.rank}.json'
        self.stage, self.error, self.session = 'ready', None, None
        self.touch()

    def touch(self):
        atomic_json(self.path, dict(token=self.token, participant=self.rank, group=self.group,
            config_sha256=self.config_hash, mode=self.layout.mode, participants=self.layout.participants,
            hostname=socket.gethostname(), pid=os.getpid(), registered_at=self.registered_at,
            heartbeat=time.time(), stage=self.stage, error=self.error,
            session=self.session.name if self.session else None))

    def peer(self, slot):
        item = read_json(self.state / f'participant_{slot}.json')
        if item and (item.get('group') != self.group or item.get('config_sha256') != self.config_hash
                     or item.get('participants') != self.layout.participants or item.get('mode') != self.layout.mode):
            if lock_is_held(self.state / f'participant_{slot}.lock'):
                raise RuntimeError(f'Participant {slot} belongs to another job, topology or inference configuration')
            return None
        return item

    def tick(self):
        self.touch()
        if self.session is None:
            return
        members = read_json(self.session / 'members.json')['tokens']
        for slot in range(self.layout.participants):
            if slot == self.rank:
                continue
            item = self.peer(slot)
            if not item or item.get('token') != members[str(slot)]:
                raise RuntimeError(f'Participant {slot} restarted; resume same command on all nodes')
            if item.get('error'):
                raise RuntimeError(f'Participant {slot} failed: {item["error"]}')
            if time.time() - item['heartbeat'] > self.args.peer_timeout:
                raise RuntimeError(f'Participant {slot} heartbeat expired; partial shards retained')

    def rendezvous(self):
        deadline = time.monotonic() + self.args.join_timeout
        print(f'[EGM-8B RGB-T] participant={self.rank}/{self.layout.participants} mode={self.layout.mode} '
              f'host={socket.gethostname()} group={self.group}; waiting for participants', flush=True)
        while time.monotonic() < deadline:
            self.touch()
            peers = {i: self.peer(i) for i in range(self.layout.participants) if i != self.rank}
            for i, item in peers.items():
                if item and item.get('error') and lock_is_held(self.state / f'participant_{i}.lock'):
                    raise RuntimeError(f'Participant {i} failed during rendezvous: {item["error"]}')
            if self.rank == 0:
                ready = all(item and not item.get('error')
                    and time.time() - item['heartbeat'] <= self.args.peer_timeout
                    and lock_is_held(self.state / f'participant_{i}.lock') for i, item in peers.items())
                if ready:
                    tokens = {'0': self.token, **{str(i): v['token'] for i, v in peers.items()}}
                    if self.session is None or read_json(self.session / 'members.json').get('tokens') != tokens:
                        self.session = self.state / uuid.uuid4().hex
                        self.session.mkdir()
                        members = dict(tokens=tokens, session=self.session.name, group=self.group,
                                       config_sha256=self.config_hash)
                        atomic_json(self.session / 'members.json', members)
                        atomic_json(self.state / 'current_session.json', members)
                    if all(self.peer(i).get('session') == self.session.name for i in peers):
                        atomic_json(self.session / 'start.json', dict(start=True))
                        self.stage = 'running'
                        self.touch()
                        return
            else:
                current, leader = read_json(self.state / 'current_session.json'), self.peer(0)
                if (current and leader and current.get('tokens', {}).get(str(self.rank)) == self.token
                        and current['tokens'].get('0') == leader.get('token')
                        and current.get('config_sha256') == self.config_hash):
                    self.session = self.state / current['session']
                    self.touch()
                    if (self.session / 'start.json').exists():
                        self.stage = 'running'
                        self.touch()
                        return
            time.sleep(self.args.poll_interval)
        raise RuntimeError(f'Missing peer controller after {self.args.join_timeout}s. '
                           'Use one eight-GPU node; if torchrun launches per GPU, all eight ranks must enter; '
                           'no predictions deleted.')

    def fail(self, exc):
        self.error, self.stage = f'{type(exc).__name__}: {exc}', 'failed'
        self.touch()
        if self.session:
            atomic_json(self.session / f'failed_participant_{self.rank}.json', dict(error=self.error))

    def close(self):
        for handle in reversed(self.handles):
            handle.close()


def evaluator_options(args):
    result = ['--num-shards', '8', '--model', str(args.model),
        '--data-root', str(args.data_root), '--split-root', str(args.split_root),
        '--datasets', *args.datasets, '--splits', *args.splits,
        '--log-interval', str(args.log_interval), '--seed', str(args.seed),
        '--concurrency', str(args.concurrency), '--max-tokens', str(args.max_tokens), '--timeout', str(args.timeout)]
    if args.limit is not None:
        result += ['--limit', str(args.limit)]
    return result


def inference_config(args):
    fields=dict(operator='raw RGB+T native SGLang EGM visual feature sum; no averaging',
        precision='unchanged native SGLang0.5.5 dtype auto and original official REC/sampling/parser',workers=8,
        cuda_graph_max_bs=16,
        sample_rule='global index modulo eight within every split',
        model=str(args.model.resolve()),data_root=str(args.data_root.resolve()),split_root=str(args.split_root.resolve()),
        datasets=args.datasets,splits=args.splits,limit=args.limit,seed=args.seed,concurrency=args.concurrency,
        max_tokens=args.max_tokens,timeout=args.timeout)
    fields['sources']={name:sha256(ROOT/name) for name in (
        'scripts/evaluate_egm_rgbt_zenith.py','scripts/egm_rgbt_runtime_zenith.py',
        'scripts/egm_rgbt_bootstrap_zenith.py','scripts/run_egm_rgbt_parallel_zenith.py',
        'scripts/custom_tasks/egm8b_rgbt_zenith.sh','scripts/egm_protocol.py',
        'scripts/evaluate_egm.py','scripts/evaluate_egm_thermal_zenith.py',
        'scripts/custom_tasks/egm8b.sh','scripts/custom_tasks/egm8b_t_zenith.sh',
        'scripts/rexseek_resume.py','scripts/verify_mllm_zero_shot.py',
        'vendor/EGM/verl/scripts/sglang_infer.py','vendor/EGM/verl/scripts/sglang_infer.sh',
        'checkpoints/egm-8b/config.json','checkpoints/egm-8b/preprocessor_config.json',
        'checkpoints/egm-8b/chat_template.jinja','checkpoints/egm-8b/model.safetensors.index.json',
        'checkpoints/egm-8b/integrity_verified.json')}
    import importlib.util
    spec=importlib.util.find_spec('sglang')
    if spec is None or not spec.submodule_search_locations: raise ImportError('Native SGLang not found')
    folder=Path(next(iter(spec.submodule_search_locations)))
    fields['native_engine_source_sha256']={'sglang/'+name:sha256(folder/name) for name in (
        'srt/models/qwen3_vl.py','srt/multimodal/processors/qwen_vl.py',
        'srt/multimodal/processors/base_processor.py','srt/managers/mm_utils.py',
        'srt/managers/schedule_batch.py','srt/configs/model_config.py','srt/utils/common.py',
        'launch_server.py','srt/server_args.py')}
    return fields


def setup_session(root, layout, args, env):
    guard = (root / '.configuration.lock').open('a')
    fcntl.flock(guard, fcntl.LOCK_EX)
    try:
        config = inference_config(args)
        saved = read_json(root / 'parallel_mod8_config.json')
        if saved is not None and saved != config:
            changed = sorted(k for k in set(saved) | set(config) if saved.get(k) != config.get(k))
            raise ValueError('Parallel inference configuration mismatch: ' + ', '.join(changed))
        if saved is None:
            if any((root / name).exists() for name in ('protocol.json', 'metrics.json', 'shards')):
                raise ValueError('Output already contains unowned results; use original launcher and protocol')
            atomic_json(root / 'parallel_mod8_config.json', config)
        state = root / '.parallel_nodes'
        if state.is_dir():
            for path in state.glob('participant_*.json'):
                item = read_json(path)
                if lock_is_held(path.with_suffix('.lock')) and (
                    item.get('mode') != layout.mode or item.get('participants') != layout.participants):
                    raise ValueError('An active controller has a different transport layout; stop it first')
        identifier = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        return Session(root, layout, identifier, args, env)
    finally:
        guard.close()


def forward_logs(logs, offsets, buffers):
    for rank, path in logs.items():
        if not path.exists():
            continue
        with path.open('rb') as stream:
            stream.seek(offsets[rank])
            block = stream.read(256 * 1024)
            offsets[rank] = stream.tell()
        block = buffers.get(rank, b'') + block
        lines = block.split(b'\n')
        buffers[rank] = lines.pop()
        for line in lines:
            if line.strip():
                print(f'[GPU{rank}] ' + line.decode('utf8', errors='replace'), flush=True)


def stop_children(processes):
    for proc in processes:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 10
    for proc in processes:
        try:
            proc.wait(timeout=max(.01, deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()


def run(args, env=None, gpu_count=None, worker_command=None, merge_command=None):
    env = dict(os.environ if env is None else env)
    if gpu_count is None and not args.plan_only:
        gpu_count = visible_gpu_count(env)
    layout = detect_layout(args, env, gpu_count)
    output = args.output.resolve()
    for protected in ('custom_official_rgb', 'custom_official_t'):
        p = (ROOT / 'runs' / protected).resolve()
        if p == output or p in output.parents:
            raise ValueError('RGB-T launcher cannot write into single-modality outputs')
    if args.plan_only:
        assignments = [dict(global_rank=rank, node_rank=rank // layout.gpus_per_node,
            logical_gpu=rank % layout.gpus_per_node, sample_rule=f'index % 8 == {rank}') for rank in range(8)]
        print(json.dumps(dict(nodes=layout.nodes, gpus_per_node=layout.gpus_per_node,
            launch_mode=layout.mode, participants=layout.participants,
            participant_rank=layout.participant_rank, layout_source=layout.source,
            assignments=assignments, output=str(args.output)), indent=2), flush=True)
        return
    if layout.mode == 'per_node' and gpu_count < layout.gpus_per_node:
        raise RuntimeError(f'Requires {layout.gpus_per_node} scheduler-visible GPUs per node; found {gpu_count}')
    output = args.output.resolve()
    for protected in ('custom_official_rgb', 'custom_official_t'):
        p = (ROOT / 'runs' / protected).resolve()
        if p == output or p in output.parents:
            raise ValueError('RGB-T launcher cannot write into single-modality outputs')
    output.mkdir(parents=True, exist_ok=True)
    session = setup_session(output, layout, args, env)
    processes, streams, logs, offsets, buffers = [], [], {}, {}, {}
    previous_signals = {}
    try:
        if session.rank == 0:
            session.handles += [acquire_lock(output / '.parallel.lock'), acquire_lock(output / '.evaluation.lock')]
        def stopped(signum, _):
            raise KeyboardInterrupt(f'received signal {signum}')
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous_signals[signum] = signal.signal(signum, stopped)
        session.rendezvous()
        workers = layout.workers if layout.workers else tuple(
            (session.rank * layout.gpus_per_node + local, local) for local in range(layout.gpus_per_node))
        bootstrap = ROOT / 'scripts/egm_rgbt_bootstrap_zenith.py'
        for rank, device in workers:
            shard = output / 'shards' / str(rank)
            log = output / f'worker_{rank}.log'
            logs[rank] = log
            offsets[rank] = log.stat().st_size if log.exists() else 0
            streams.append(log.open('a'))
            child_env = dict(env, PROJECT_ROOT=str(ROOT), PYTHONUNBUFFERED='1')
            # SGLang uses Unix sockets: short per-worker directory on home storage.
            child_env['TMPDIR'] = str(ROOT.parents[1] / '.tmp' / ('egmr_' + session.token[:10] + '_' + str(rank)))
            child_env['TMP'] = child_env['TEMP'] = child_env['TMPDIR']
            Path(child_env['TMPDIR']).mkdir(parents=True, exist_ok=True)
            command = ([sys.executable, '-u', str(bootstrap), '--output', str(shard),
                '--shard-id', str(rank), '--device', f'cuda:{device}', *evaluator_options(args)]
                if worker_command is None else worker_command(rank, device, shard))
            proc = subprocess.Popen(command, stdout=streams[-1], stderr=subprocess.STDOUT,
                                    env=child_env, start_new_session=True)
            processes.append(proc)
            print(f'participant={session.rank} worker={rank} logical_gpu={device} pid={proc.pid} '
                  f'index%8={rank} log={log}', flush=True)
        reported = set()
        merge_proc = None
        while True:
            session.tick()
            forward_logs(logs, offsets, buffers)
            for (rank, _), proc in zip(workers, processes):
                status = proc.poll()
                if status is not None and status != 0:
                    raise RuntimeError(f'Worker {rank} exited {status}; inspect worker_{rank}.log; partial predictions retained')
                if status == 0 and rank not in reported:
                    protocol = output / 'shards' / str(rank) / 'protocol.json'
                    if not protocol.is_file():
                        raise ValueError(f'Worker {rank} exited without a protocol.json')
                    atomic_json(session.session / f'worker_{rank}.complete.json',
                        dict(rank=rank, participant=session.rank, token=session.token, protocol_sha256=sha256(protocol)))
                    reported.add(rank)
            all_done = all((session.session / f'worker_{rank}.complete.json').exists() for rank in range(8))
            if all_done and session.rank == 0 and merge_proc is None:
                members = read_json(session.session / 'members.json')['tokens']
                for rank in range(8):
                    marker = read_json(session.session / f'worker_{rank}.complete.json')
                    owner = rank if layout.mode == 'per_gpu' else rank // layout.gpus_per_node
                    if marker['participant'] != owner or marker['token'] != members[str(owner)]:
                        raise ValueError(f'Worker {rank} completion belongs to another launch')
                    if marker['protocol_sha256'] != sha256(output / 'shards' / str(rank) / 'protocol.json'):
                        raise ValueError(f'Worker {rank} protocol changed after completion')
                session.stage = 'merging'
                session.touch()
                command = ([sys.executable, '-u', str(bootstrap), '--output', str(output),
                    '--merge-only', *evaluator_options(args)] if merge_command is None else merge_command(output))
                merge_log = output / 'merge.log'
                logs['merge'], offsets['merge'] = merge_log, merge_log.stat().st_size if merge_log.exists() else 0
                streams.append(merge_log.open('a'))
                merge_proc = subprocess.Popen(command, stdout=streams[-1], stderr=subprocess.STDOUT,
                                               env=env, start_new_session=True)
                processes.append(merge_proc)
                print(f'[EGM-8B RGB-T] merging eight shards; pid={merge_proc.pid} log={merge_log}', flush=True)
            if merge_proc is not None:
                status = merge_proc.poll()
                if status is not None:
                    if status != 0:
                        raise RuntimeError(f'Merge failed with exit {status}; preserve shards and inspect merge.log')
                    completion = read_json(output / 'complete.json')
                    if completion is None or not (completion.get('selected_complete') or completion.get('complete')):
                        raise ValueError('Merger exited without selected-complete certification')
                    atomic_json(session.session / 'merged.json', dict(complete=True, token=session.token))
            if (session.session / 'merged.json').exists():
                session.stage = 'complete'
                session.touch()
                forward_logs(logs, offsets, buffers)
                print(f'[EGM-8B RGB-T] participant {session.rank}: eight shards merged into {output}', flush=True)
                return
            time.sleep(args.poll_interval)
    except BaseException as exc:
        session.fail(exc)
        raise
    finally:
        stop_children(processes)
        forward_logs(logs, offsets, buffers)
        for rank, buffer in buffers.items():
            if buffer.strip():
                print(f'[GPU{rank}] ' + buffer.decode('utf8', errors='replace'), flush=True)
        for stream in streams:
            stream.close()
        for signum, handler in previous_signals.items():
            signal.signal(signum, handler)
        session.close()


def argument_parser():
    home = Path(os.environ.get('EGM_DATA_HOME', str(ROOT.parents[1])))
    data = home / 'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/custom_official_rgbt/egm8b/full')
    parser.add_argument('--model', type=Path, default=ROOT / 'checkpoints/egm-8b')
    parser.add_argument('--data-root', type=Path, default=data / 'image_data')
    parser.add_argument('--split-root', type=Path, default=data / 'ref_data_shuffled')
    parser.add_argument('--datasets', choices=DATASETS, nargs='+', default=list(DATASETS))
    parser.add_argument('--splits', choices=SPLITS, nargs='+', default=list(SPLITS))
    parser.add_argument('--limit', type=int)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--log-interval', type=int, default=20)
    parser.add_argument('--concurrency', type=int, default=16)
    parser.add_argument('--max-tokens', type=int, default=4096)
    parser.add_argument('--timeout', type=float, default=900)
    parser.add_argument('--nodes', type=int, choices=(1,), default=1)
    parser.add_argument('--gpus-per-node', type=int, choices=(8,), default=8)
    parser.add_argument('--node-rank', choices=('auto', '0'), default='auto')
    parser.add_argument('--join-timeout', type=float, default=600)
    parser.add_argument('--peer-timeout', type=float, default=180)
    parser.add_argument('--poll-interval', type=float, default=1)
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Resume always enabled; identical protocol required')
    return parser


def main():
    parser = argument_parser()
    args = parser.parse_args()
    if args.seed != 42:
        parser.error('Preserve original EGM serving seed42')
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive')
    if len(set(args.datasets))!=len(args.datasets) or len(set(args.splits))!=len(args.splits):
        parser.error('Repeated datasets/splits forbidden')
    if args.log_interval <= 0 or min(args.concurrency,args.max_tokens,args.timeout,args.join_timeout, args.peer_timeout, args.poll_interval) <= 0:
        parser.error('Log interval and timeouts must be positive')
    run(args)


if __name__ == '__main__':
    main()
