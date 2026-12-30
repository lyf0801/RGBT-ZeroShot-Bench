"""Two frozen TreeVGR replicas with single-GPU checkpoint continuation."""

import argparse
from datetime import timedelta
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

import evaluate_treevgr_rgbt as evaluator
from rexseek_resume import append_row, atomic_json, read_rows
from treevgr_rgbt_runtime import Runtime


def infer_row(meta, pairs, runtime, device):
    rgb_path, thermal_path = pairs[meta["filename"]]
    rgb = evaluator.read_rgb(rgb_path)
    thermal, thermal_mode = evaluator.read_thermal(thermal_path)
    if rgb.shape != thermal.shape:
        raise ValueError(f"RGB/T decoded pixel geometry differs: {meta['filename']}")
    seed = evaluator.seed_for(meta["dataset"], meta["split"], meta["index"], meta["caption"])
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    result = runtime(rgb_path, thermal, meta["caption"], seed)
    torch.cuda.synchronize(device)
    box = result["pred_xyxy"]
    return dict(
        meta, **result, width=rgb.shape[1], height=rgb.shape[0],
        iou=float(evaluator.box_iou_float32(box, meta["gt_xyxy"])) if box is not None else 0.,
        seed=seed, thermal_mode=thermal_mode,
        rgb_pixels_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
        thermal_pixels_sha256=hashlib.sha256(thermal.tobytes()).hexdigest(),
        predictor_seconds=time.perf_counter() - started, fusion="A+B",
    )


def load_protocol(args, annotations, world):
    path = args.output / "protocol.json"
    # The canonical protocol and rows retain the single-GPU inference schema.
    # Record the parallel execution separately so the original entry can still
    # resume from the last merged split if needed.
    spec = evaluator.protocol(args, annotations)
    if path.exists():
        saved = json.loads(path.read_text())
        changed = sorted(key for key in saved.keys() | spec.keys() if saved.get(key) != spec.get(key))
        if changed:
            raise ValueError(f"TreeVGR RGB-T protocol mismatch: {', '.join(changed)}")
    elif any(args.output.glob("rgbtvg_*/*_predictions.jsonl")):
        raise ValueError("TreeVGR predictions without protocol")
    else:
        atomic_json(path, spec)
    execution = args.output / ".shards" / "treevgr_ddp.json"
    metadata = dict(
        protocol_sha256=evaluator.sha256(path),
        runner_sha256=evaluator.sha256(__file__),
        world_size=world, assignment="original split index modulo world size",
        cuda_launch_blocking=os.environ.get("CUDA_LAUNCH_BLOCKING"),
    )
    if execution.exists() and json.loads(execution.read_text()) != metadata:
        raise ValueError(f"Parallel TreeVGR execution metadata differs: {execution}")
    if not execution.exists():
        execution.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(execution, metadata)
    return metadata["protocol_sha256"]


def shard_path(output, dataset, split, rank):
    return output / ".shards" / f"rank_{rank:02d}" / dataset / f"{split}_predictions.jsonl"


def merge_split(output, path, dataset, split, prefix, expected, world):
    merged = prefix + [None] * (len(expected) - len(prefix))
    for rank in range(world):
        part = shard_path(output, dataset, split, rank)
        indices = range(len(prefix) + (rank - len(prefix)) % world, len(expected), world)
        rows = read_rows(part)
        evaluator.verify_rows(rows, [expected[i] for i in indices], part)
        if len(rows) != len(indices):
            raise ValueError(f"Incomplete TreeVGR shard: {part}")
        for index, row in zip(indices, rows):
            merged[index] = row
    evaluator.verify_rows(merged, expected, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in merged:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    return merged


def evaluate(args, rank, world):
    torch.set_num_threads(4)
    device = f"cuda:{rank}"
    torch.cuda.set_device(device)
    plans, annotations, pairs, modes = evaluator.build_plans(args, check_headers=rank == 0)
    protocol_hash = None
    if rank == 0:
        print(f"Preflight passed: {len(plans)} splits, {sum(len(p[3]) for p in plans)} expressions, "
              f"{len(pairs)} paired images; thermal modes={modes}", flush=True)
        protocol_hash = load_protocol(args, annotations, world)
    dist.barrier()

    runtime = None
    metrics_path = args.output / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if rank == 0 and metrics_path.exists() else {}
    for dataset, split, _, expected, full_count in plans:
        path = args.output / dataset / f"{split}_predictions.jsonl"
        prefix = read_rows(path)
        evaluator.verify_rows(prefix, expected, path)
        pending = len(prefix) != len(expected)
        if pending:
            # The original file is an immutable prefix while ranks write their
            # own ordered suffixes. Only rank 0 replaces it after full coverage.
            shard = shard_path(args.output, dataset, split, rank)
            shard.parent.mkdir(parents=True, exist_ok=True)
            expected_shard = [meta for meta in expected[len(prefix):] if meta["index"] % world == rank]
            rows = read_rows(shard, repair_tail=True)
            evaluator.verify_rows(rows, expected_shard, shard)
            print(f"{dataset}/{split} rank={rank}: reusing {len(prefix)} merged, "
                  f"resuming {len(rows)}/{len(expected_shard)} assigned", flush=True)
            if len(rows) < len(expected_shard):
                if runtime is None:
                    runtime = Runtime(evaluator.CHECKPOINT, device)
                    print(f"TreeVGR RGB-T rank={rank} loaded on {device}", flush=True)
                started = time.perf_counter()
                with shard.open("a", encoding="utf-8") as stream:
                    for meta in expected_shard[len(rows):]:
                        row = infer_row(meta, pairs, runtime, device)
                        evaluator.verify_rows([row], [meta], shard)
                        append_row(stream, row)
                        rows.append(row)
                        if len(rows) == 1 or len(rows) % args.log_interval == 0 or len(rows) == len(expected_shard):
                            print(f"{dataset}/{split} rank={rank} {len(rows)}/{len(expected_shard)} "
                                  f"index={meta['index']} elapsed={time.perf_counter()-started:.1f}s", flush=True)

        dist.barrier()
        if rank == 0:
            merged = merge_split(args.output, path, dataset, split, prefix, expected, world) if pending else prefix
            result = evaluator.summary(merged, full_count, len(expected))
            metrics.setdefault(dataset, {})[split] = result | {"prediction_file": str(path.relative_to(evaluator.ROOT))}
            atomic_json(metrics_path, metrics)
            print(f"{dataset}/{split}: {len(merged)}/{len(expected)} verified, "
                  f"Acc50={100*result['acc50']:.2f} Acc70={100*result['acc70']:.2f}", flush=True)
        dist.barrier()

    if rank == 0:
        results = [r for splits in metrics.values() for r in splits.values()]
        atomic_json(args.output / "complete.json", dict(
            complete=all(r["complete"] for r in results), selected_complete=True,
            records=sum(r["n"] for r in results), actual_gpu_count=world,
            distributed=True, protocol_sha256=protocol_hash,
        ))
        print("TreeVGR RGB-T evaluation complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = evaluator.ROOT / "runs/custom_official_rgbt/treevgr"
    home = Path(os.environ.get("ZENITH_HOME", str(evaluator.ROOT.parents[1])))
    data = home / "RGBTGrounding/dataset_and_pretrain_model/datasets/VG"
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=data / "image_data")
    parser.add_argument("--split-root", type=Path, default=data / "ref_data_shuffled")
    parser.add_argument("--datasets", nargs="+", choices=evaluator.DATASETS, default=list(evaluator.DATASETS))
    parser.add_argument("--splits", nargs="+", choices=evaluator.SPLITS, default=list(evaluator.SPLITS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--log-interval", type=int, default=20)
    args = parser.parse_args()
    args.home, args.device, args.output = home, "cuda:0", args.output.resolve()
    if not args.output.is_relative_to(root.resolve()):
        parser.error(f"TreeVGR RGB-T output must remain under {root}")
    if args.output.name == "full" and (
        args.limit is not None or args.datasets != list(evaluator.DATASETS) or args.splits != list(evaluator.SPLITS)
    ):
        parser.error("Use a separate output directory for a subset of the benchmark")
    if (args.limit is not None and args.limit <= 0) or args.log_interval <= 0:
        parser.error("Limit and log interval must be positive")
    if len(set(args.datasets)) != len(args.datasets) or len(set(args.splits)) != len(args.splits):
        parser.error("Duplicate dataset or split")
    world, rank, local_rank = (int(os.environ[key]) for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK"))
    if world != 2 or rank != local_rank or torch.cuda.device_count() < 2:
        raise RuntimeError("TreeVGR RGB-T requires two visible GPUs on one node")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".evaluation.lock").open("a") as lock:
        if rank == 0:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(f"Another TreeVGR evaluation is writing {args.output}") from None
        dist.init_process_group("gloo", timeout=timedelta(hours=4))
        try:
            evaluate(args, rank, world)
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
