#!/usr/bin/env python3
"""Run independent UFO RGB-T replicas with per-split sample-index modulo sharding."""
import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from datasets.rgbt_grounding import split_path
from evaluate_ufo_zenith import DATASETS, SPLITS, gt_box
from rexseek_resume import atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32
import torch


def merge(root, workers, split_root, limit):
    protocols = [json.loads((root / "shards" / str(rank) / "protocol.json").read_text()) for rank in range(workers)]
    common = {key: value for key, value in protocols[0].items() if key != "shard_id"}
    for rank, protocol in enumerate(protocols):
        if protocol.get("shard_id") != rank or protocol.get("num_shards") != workers or {k: v for k, v in protocol.items() if k != "shard_id"} != common:
            raise ValueError(f"Worker protocol mismatch at rank {rank}")
    metrics = {}
    for key, digest in common["annotations"].items():
        dataset, split = key.split("/")
        annotation = split_path(split_root, dataset, split)
        if hashlib.sha256(annotation.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Annotation changed: {key}")
        records = torch.load(annotation, map_location="cpu", weights_only=False)
        selected = records[:limit] if limit else records
        rows = []
        for rank in range(workers):
            part = read_rows(root / "shards" / str(rank) / dataset / f"{split}_predictions.jsonl")
            if any(row["index"] % workers != rank for row in part):
                raise ValueError(f"Wrong rank ownership: {key}/{rank}")
            rows.extend(part)
        rows.sort(key=lambda row: row["index"])
        if len(rows) != len(selected):
            raise ValueError(f"Incomplete {key}: {len(rows)}/{len(selected)}")
        c50 = c70 = invalid = multiple = 0
        iou_sum = 0.0
        for index, (row, record) in enumerate(zip(rows, selected)):
            gt = gt_box(record)
            if (row.get("index") != index or row.get("filename") != record[0]
                    or row.get("caption") != str(record[3]) or row.get("gt_xyxy") != gt
                    or row.get("modality") != "RGB-T"):
                raise ValueError(f"Prediction identity mismatch {key}:{index}")
            pred = row.get("pred_xyxy")
            iou = box_iou_float32(pred, gt) if pred else 0.0
            row["iou"] = iou
            c50 += int(iou >= .5); c70 += int(iou >= .7); invalid += int(pred is None)
            multiple += int(len(row.get("candidate_boxes", [])) > 1); iou_sum += iou
        target = root / dataset / f"{split}_predictions.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix(".tmp")
        with temp.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(target)
        n = len(rows)
        metrics.setdefault(dataset, {})[split] = dict(n=n, full_split_n=len(records), complete=n == len(records),
            correct50=c50, correct70=c70, invalid=invalid, multiple_box_responses=multiple,
            acc50=c50/max(n, 1), acc70=c70/max(n, 1), mean_iou=iou_sum/max(n, 1), prediction_file=str(target))
    atomic_json(root / "protocol.json", dict(common, parallel_workers=workers,
        sharding="within each split: global sample index modulo workers",
        merge="exact coverage, sorted source index, and independent float32 IoU recomputation"))
    atomic_json(root / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


def forward(logs, offsets):
    for rank, path in enumerate(logs):
        if not path.exists():
            continue
        with path.open("rb") as stream:
            stream.seek(offsets[rank])
            data = stream.read(262144)
            offsets[rank] = stream.tell()
        for line in data.decode("utf-8", errors="replace").splitlines():
            if line.strip():
                print(f"[GPU{rank}] {line}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-root", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--merge-only", action="store_true")
    args, extra = parser.parse_known_args()
    if not 1 <= args.workers <= 8:
        parser.error("--workers must be between 1 and 8")
    if any(arg.split("=", 1)[0] in ("--output", "--device", "--num-shards", "--shard-id", "--data-root", "--split-root") for arg in extra):
        parser.error("Launcher-managed option supplied twice")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / ".parallel.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.merge_only:
        merge(root, args.workers, args.split_root, args.limit)
        return
    if torch.cuda.device_count() < args.workers:
        raise RuntimeError(f"Requires {args.workers} scheduler-visible GPUs, found {torch.cuda.device_count()}")
    config = dict(workers=args.workers, layout=f"sample_index_mod{args.workers}_per_split",
        data_root=str(args.data_root), split_root=str(args.split_root), limit=args.limit, arguments=extra)
    cfgpath = root / "parallel_config.json"
    if cfgpath.exists() and json.loads(cfgpath.read_text()) != config:
        raise ValueError("Parallel configuration mismatch")
    if not cfgpath.exists() and (root / "protocol.json").exists():
        raise ValueError("Output has incompatible earlier layout")
    atomic_json(cfgpath, config)
    for rank in range(args.workers):
        print(f"GPU{rank}: each split uses sample_index % {args.workers} == {rank}", flush=True)
    procs, streams, logs, offsets = [], [], [], []
    worker = ROOT / "scripts/custom_tasks/ufo_rgbt_worker_zenith.sh"

    def stop(sig, _frame):
        raise KeyboardInterrupt(f"received signal {sig}")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        for rank in range(args.workers):
            shard = root / "shards" / str(rank)
            log = root / f"worker_{rank}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            logs.append(log)
            offsets.append(log.stat().st_size if log.exists() else 0)
            streams.append(log.open("a"))
            env = os.environ.copy()
            env["TMPDIR"] = str(ROOT / "runs/task_tmp/ufo_rgbt" / root.name / str(rank))
            cmd = ["bash", str(worker), "--device", f"cuda:{rank}", "--num-shards", str(args.workers),
                   "--shard-id", str(rank), "--data-root", str(args.data_root), "--split-root", str(args.split_root),
                   "--output", str(shard), "--resume", *extra]
            if args.limit:
                cmd += ["--limit", str(args.limit)]
            proc = subprocess.Popen(cmd, stdout=streams[-1], stderr=subprocess.STDOUT, env=env, start_new_session=True)
            procs.append(proc)
            print(f"worker={rank} logical_gpu={rank} pid={proc.pid} log={log}", flush=True)
        while any(proc.poll() is None for proc in procs):
            forward(logs, offsets)
            failed = [(rank, proc.returncode) for rank, proc in enumerate(procs) if proc.poll() not in (None, 0)]
            if failed:
                raise RuntimeError(f"Worker failure {failed}; rerun same command to resume")
            time.sleep(1)
        forward(logs, offsets)
        if any(proc.returncode for proc in procs):
            raise RuntimeError("A worker failed")
        if "--check-only" not in extra:
            merge(root, args.workers, args.split_root, args.limit)
    finally:
        for proc in procs:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for proc in procs:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
        forward(logs, offsets)
        for stream in streams:
            stream.close()


if __name__ == "__main__":
    main()
