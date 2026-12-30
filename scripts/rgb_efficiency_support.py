"""Measurement-only helpers. Never imported by accuracy evaluators."""
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+'.tmp')
    with temporary.open('w', encoding='utf8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def atomic_text(path, value):
    """Publish a small control value without exposing a partial write."""
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(value, encoding='utf8')
    temporary.replace(path)


def quantile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered)-1)*fraction
    lo = int(position)
    hi = min(lo+1, len(ordered)-1)
    return ordered[lo]+(position-lo)*(ordered[hi]-ordered[lo])


def timing_summary(rows):
    if not rows or any(row['request_seconds'] <= 0 for row in rows):
        raise ValueError('Timing summary requires completed requests with positive durations')
    seconds = [r['request_seconds'] for r in rows]
    total = sum(seconds)
    valid = sum(r['pred_xyxy'] is not None for r in rows)
    return dict(n=len(rows), measured_seconds=total,
                mean_latency_ms=1000*total/len(rows),
                p50_latency_ms=1000*quantile(seconds, .5),
                p95_latency_ms=1000*quantile(seconds, .95),
                sequential_requests_per_second=len(rows)/total,
                fps=len(rows)/total, valid_box_requests_per_second=valid/total,
                invalid=len(rows)-valid, invalid_rate=(len(rows)-valid)/len(rows),
                correct50=sum(r['iou'] >= .5 for r in rows),
                correct70=sum(r['iou'] >= .7 for r in rows),
                acc50=sum(r['iou'] >= .5 for r in rows)/len(rows),
                acc70=sum(r['iou'] >= .7 for r in rows)/len(rows),
                measured_gpu_hours=total/3600,
                percentiles='linear interpolation between sorted observations')


class Memory(ctypes.Structure):
    _fields_ = [('total', ctypes.c_ulonglong), ('free', ctypes.c_ulonglong),
               ('used', ctypes.c_ulonglong)]


class UUID(ctypes.Structure):
    _fields_ = [('bytes', ctypes.c_ubyte*16)]


class NvmlSampler:
    """Sample the physical device selected by CUDA's actual logical mapping.

    Direct system NVML bindings avoid installing/replacing model dependencies.
    All samples are retained, with actual timestamps and gaps; 10ms is a target
    interval, not a promise of 10ms scheduler precision or instantaneous maxima.
    """
    interval = .01

    def __init__(self, logical_index=0):
        self.nvml = ctypes.CDLL('libnvidia-ml.so.1')
        self.cuda = ctypes.CDLL('libcuda.so.1')
        self.check(self.nvml.nvmlInit_v2(), 'nvmlInit_v2')
        try:
            self.check(self.cuda.cuInit(0), 'cuInit')
            device = ctypes.c_int()
            self.check(self.cuda.cuDeviceGet(ctypes.byref(device), logical_index), 'cuDeviceGet')
            uuid = UUID()
            function = getattr(self.cuda, 'cuDeviceGetUuid_v2', self.cuda.cuDeviceGetUuid)
            self.check(function(ctypes.byref(uuid), device), 'cuDeviceGetUuid')
            raw = bytes(uuid.bytes).hex()
            self.uuid = 'GPU-'+ '-'.join([raw[:8], raw[8:12], raw[12:16], raw[16:20], raw[20:]])
            self.handle = ctypes.c_void_p()
            self.check(self.nvml.nvmlDeviceGetHandleByUUID(self.uuid.encode(), ctypes.byref(self.handle)),
                       'nvmlDeviceGetHandleByUUID')
            self.samples = []
            self.errors = []
            self.phase = 'startup'
            self.stop_event = threading.Event()
            self.thread = None
            self.sample()
        except BaseException:
            self.nvml.nvmlShutdown()
            raise

    @staticmethod
    def check(code, operation):
        if code != 0:
            raise RuntimeError(f'{operation} failed, status={code}')

    def sample(self):
        memory = Memory()
        self.check(self.nvml.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(memory)),
                   'nvmlDeviceGetMemoryInfo')
        row = dict(monotonic_ns=time.perf_counter_ns(), unix_time_ns=time.time_ns(),
                   phase=self.phase, used_bytes=int(memory.used), total_bytes=int(memory.total))
        self.samples.append(row)
        return row

    def start(self):
        def run():
            while not self.stop_event.wait(self.interval):
                try:
                    self.sample()
                except BaseException as error:
                    self.errors.append(repr(error))
                    self.stop_event.set()
        self.thread = threading.Thread(target=run, name='nvml-10ms', daemon=True)
        self.thread.start()

    def set_phase(self, phase):
        self.phase = phase
        self.sample()

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()
        self.sample()

    def summary(self):
        samples = list(self.samples)
        phases = {}
        for phase in sorted({s['phase'] for s in samples}):
            rows = [s for s in samples if s['phase'] == phase]
            gaps = [(b['monotonic_ns']-a['monotonic_ns'])/1e6 for a, b in zip(rows, rows[1:])]
            phases[phase] = dict(sampled_peak_bytes=max(r['used_bytes'] for r in rows),
                                 sampled_peak_gib=max(r['used_bytes'] for r in rows)/1024**3,
                                 samples=len(rows), max_sample_gap_ms=max(gaps, default=None))
        return dict(gpu_uuid=self.uuid, target_interval_ms=10, phases=phases,
                    measurement='NVML sampled device memory, not exact instantaneous peak',
                    sampling_errors=self.errors)

    def close(self):
        self.nvml.nvmlShutdown()


class ProcessNvmlSampler(NvmlSampler):
    """Use a separate stdlib-only process; native/model GIL holds cannot block it."""
    def __init__(self, logical_index=0):
        super().__init__(logical_index)
        self.worker = None
        self.directory = None

    def start(self):
        self.directory = tempfile.TemporaryDirectory(prefix='ape-eff-nvml-')
        directory = Path(self.directory.name)
        self.phase_file = directory/'phase'
        atomic_text(self.phase_file, 'startup\n')
        self.error_file = directory/'monitor.stderr'
        command = [sys.executable, '-u', '-S', str(Path(__file__).resolve()),
                   '--nvml-monitor', self.directory.name,
                   '--phase-file', str(self.phase_file)]
        self.worker = subprocess.Popen(command, stdout=subprocess.DEVNULL,
                                       stderr=self.error_file.open('w'), text=True)
        ready = directory/'ready'
        deadline = time.monotonic()+10
        while not ready.exists() and self.worker.poll() is None and time.monotonic() < deadline:
            time.sleep(.01)
        if not ready.exists():
            error = self.error_file.read_text(errors='replace') if self.error_file.exists() else ''
            self.worker.kill()
            self.worker.wait()
            raise RuntimeError(f'NVML monitor failed startup: {error}')

    def set_phase(self, phase):
        self.phase = phase
        if self.worker is None or self.directory is None or self.worker.poll() is not None:
            error = self.error_file.read_text(errors='replace') if getattr(self, 'error_file', None) and self.error_file.exists() else ''
            status_path = Path(self.directory.name) / 'status.json' if self.directory is not None else None
            if status_path is not None and self.worker is not None and self.worker.poll() is not None:
                deadline = time.monotonic() + 1.0
                while not status_path.exists() and time.monotonic() < deadline:
                    time.sleep(.01)
            status = status_path.read_text(errors='replace') if status_path and status_path.exists() else ''
            code = self.worker.returncode if self.worker is not None else None
            raise RuntimeError(f'NVML monitor exited before phase {phase} '
                               f'(returncode={code}, status={status}, stderr={error})')
        atomic_text(self.phase_file, phase+'\n')

    def stop(self):
        if self.worker is None or self.directory is None:
            return
        if self.worker.poll() is None:
            atomic_text(self.phase_file, 'STOP\n')
        self.worker.wait(timeout=30)
        stderr = self.error_file.read_text(errors='replace') if self.error_file.exists() else ''
        directory = Path(self.directory.name)
        samples = directory/'samples.jsonl'
        self.samples = [json.loads(line) for line in samples.open()] if samples.exists() else []
        status = directory/'status.json'
        if status.exists():
            self.errors.extend(json.loads(status.read_text())['errors'])
        if self.worker.returncode:
            self.errors.append(f'Monitor exit {self.worker.returncode}: {stderr}')
        if not self.samples:
            self.errors.append('No independent NVML samples recorded')
        self.directory.cleanup()
        self.directory = None

    def close(self):
        try:
            if self.directory is not None:
                self.stop()
        finally:
            super().close()


def monitor_main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--nvml-monitor', type=Path, required=True)
    parser.add_argument('--phase-file', type=Path, required=True)
    args = parser.parse_args()
    sampler = None
    errors = []
    try:
        # Keep initialization inside the reporting block.  NVML/driver
        # failures must be visible to the parent instead of producing an
        # unexplained early child exit.
        sampler = NvmlSampler()
        with (args.nvml_monitor/'samples.jsonl').open('x') as stream:
            (args.nvml_monitor/'ready').write_text('ready\n')
            current_phase = 'startup'
            deadline = time.perf_counter()
            stopped = False
            while not stopped:
                phase = args.phase_file.read_text().strip()
                if phase == 'STOP':
                    stopped = True
                    break
                if phase not in ('startup', 'warmup', 'measured', 'profile'):
                    raise ValueError(f'Unknown memory sampling phase {phase}')
                if phase != current_phase:
                    current_phase = phase
                    sampler.phase = phase
                if time.perf_counter() >= deadline:
                    row = sampler.sample()
                    stream.write(json.dumps(row)+'\n')
                    # This process streams samples to disk; do not retain a
                    # second, unbounded in-memory trace during long runs.
                    sampler.samples.clear()
                    deadline = time.perf_counter()+sampler.interval
    except BaseException as error:
        errors.append(repr(error))
    finally:
        atomic_json(args.nvml_monitor/'status.json', dict(errors=errors))
        if sampler is not None:
            sampler.close()


if __name__ == '__main__':
    monitor_main()
