"""Recover the fixed RGB request's operator counts inside the native DLM service.

Run with the GroundingAnything interpreter and one visible GPU. This replay
only supplements an existing timing run. Its execution time is never reported.
"""
import argparse
import contextlib
import functools
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
GA = ROOT / "vendor/GroundAnything"
BUNDLE = GA / "weights/dlm_bundle_custom"
OPS = {"aten::mm", "aten::addmm", "aten::bmm", "aten::conv2d"}


def observe_forwards():
    import torch
    import sglang.srt.entrypoints.http_server
    from sglang_gam.gam_qwen3 import FastDVLMForConditionalGeneration as Model

    native = Model.forward
    trace = Path(os.environ["GROUNDANYTHING_PROFILE_TRACE"])

    @functools.wraps(native)
    def observe(self, input_ids, positions, forward_batch, *args, **kwargs):
        if not trace.exists():
            return native(self, input_ids, positions, forward_batch, *args, **kwargs)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                    with_flops=True, record_shapes=True) as profile:
            output = native(self, input_ids, positions, forward_batch, *args, **kwargs)
        ops = [dict(name=e.key, shapes=e.input_shapes, calls=e.count, flops=e.flops)
               for e in profile.key_averages(group_by_input_shape=True)
               if e.key in OPS and e.flops]
        record = dict(phase=forward_batch.forward_mode.name, tokens=input_ids.numel(),
                      parameters=sum(p.numel() for p in self.parameters()), ops=ops)
        with trace.open("a") as stream:
            print(json.dumps(record), file=stream)
        return output

    Model.forward = observe


@contextlib.contextmanager
def service(work):
    sys.path.insert(0, str(GA))
    import yaml
    from infer.serve_sglang import build_launch
    from models.dependency_contract import verify_dependency
    from transformers import AutoTokenizer

    revision = verify_dependency("sglang")
    tokenizer = AutoTokenizer.from_pretrained(BUNDLE, trust_remote_code=True, local_files_only=True)
    mask, = tokenizer.encode("|<MASK>|", add_special_tokens=False)
    if mask != len(tokenizer) - 1:
        raise ValueError("Unexpected DLM mask ID")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    paths = [str(GA / "vendor/sglang"), str(GA / "infer/engines"), str(GA)]
    command, env, settings, config = build_launch(
        BUNDLE, work, "denoise", mask, len(tokenizer), tokenizer.convert_tokens_to_ids("<|im_end|>"),
        paths, os.environ, port=port)
    config.write_text(yaml.safe_dump(settings["algorithm_config"]))
    trace = work / "forwards.jsonl"
    env["GROUNDANYTHING_PROFILE_TRACE"] = str(trace)
    command = [sys.executable, str(Path(__file__).resolve()), *command[3:]]
    server = subprocess.Popen(command, env=env, cwd=GA, start_new_session=True)
    url = f"http://127.0.0.1:{port}/v1"
    opener = build_opener(ProxyHandler({}))
    try:
        deadline = time.monotonic() + 600
        while server.poll() is None and time.monotonic() < deadline:
            try:
                with opener.open(url + "/models", timeout=3) as response:
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError("GroundAnything service failed to start")
        trace.touch()
        yield url, trace, revision
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait()


def main():
    import evaluate_groundanything_rgb_efficiency as rgb
    from rgb_efficiency_single_sample import PROFILE_SAMPLE
    from rgb_efficiency_support import atomic_json
    from safetensors import safe_open
    import math

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    if json.loads((run / "measure_summary.json").read_text())["records"] != 2104:
        raise ValueError("Incomplete timing data")
    with (run / "measure_requests.jsonl").open() as stream:
        expected = json.loads(next(stream))
    manifest = json.loads((run / "protocol.json").read_text())["checkpoint"]
    weights = BUNDLE / "model.safetensors"
    digest = rgb.sha256_file(weights)
    if digest != manifest["sha256"][weights.name]:
        raise ValueError("Different model weights")
    with safe_open(weights, framework="pt") as tensors:
        params = sum(math.prod(tensors.get_slice(k).get_shape()) for k in tensors.keys())
    _, test = rgb.read_records()
    index, row = test[0]
    if (index, row[0], row[3]) != (0, PROFILE_SAMPLE["filename"], PROFILE_SAMPLE["caption"]):
        raise ValueError("Unexpected profile sample")
    # Legacy logs stored a null index. Match the original sample before restoring it in memory.
    if "index" in expected and expected["index"] is None:
        if (expected["filename"], expected["caption"], expected["gt_xyxy"]) != (row[0], row[3], rgb.gt_box(row)):
            raise ValueError("Legacy timing row does not match the fixed profile sample")
        expected["index"] = index
    if not (rgb.IMAGE_ROOT / row[0]).is_file():
        rgb.IMAGE_ROOT = rgb.DATA / "image_data/flir/rgb"
    contract = rgb.tokenizer_contract(ROOT / "checkpoints/groundanything/tokenizer.json")
    with tempfile.TemporaryDirectory() as work:
        with service(Path(work)) as (url, trace, revision):
            replay = rgb.request(url, "groundinganything", row, contract, 600, index=index)
            forwards = [json.loads(line) for line in trace.read_text().splitlines()]
    replay.pop("request_seconds")
    if replay != {key: value for key, value in expected.items() if key != "request_seconds"}:
        raise ValueError(f"Result differs from the timed request: {replay}")
    if len(forwards) < 2 or not all(item["ops"] for item in forwards):
        raise ValueError("Missing prefill or denoising operations")
    flops = sum(op["flops"] for item in forwards for op in item["ops"])
    result = dict(profile_sample=PROFILE_SAMPLE, source_run=run.name, status="partial",
                  parameter_count=params, checkpoint_sha256=digest, sglang_revision=revision,
                  replay=replay, forwards=forwards, single_sample_partial_gmacs=flops / 2e9,
                  coverage="CPU operator trace of GPU mm, addmm, bmm and conv2d inside SGLang")
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / "profile_summary.json", result)
    print(f"Matched timed output. {params} parameters, {len(forwards)} forwards, {flops} FLOPs")


if "GROUNDANYTHING_PROFILE_TRACE" in os.environ:
    observe_forwards()
    if __name__ == "__main__":
        from infer.sglang_server import main as run_server
        run_server()
elif __name__ == "__main__":
    main()
