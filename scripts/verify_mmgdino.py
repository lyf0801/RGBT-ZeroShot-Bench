#!/usr/bin/env python3
"""Recompute MM-Grounding-DINO Acc@0.5/0.7 from saved prediction rows."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from rexseek_resume import atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: verify_mmgdino.py RUN_DIR")
    run_dir = Path(sys.argv[1]).resolve()
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(metrics_path)
    recorded = json.loads(metrics_path.read_text())
    checks = {}
    for dataset, splits in recorded.items():
        checks[dataset] = {}
        for split, expected in splits.items():
            rows = read_rows(run_dir / dataset / f"{split}_predictions.jsonl")
            c50 = c70 = invalid = 0
            for row in rows:
                pred, gt = row["pred_xyxy"], row["gt_xyxy"]
                iou = box_iou_float32(pred, gt) if pred is not None else 0.0
                if abs(iou - float(row["iou"])) > 1e-5:
                    raise AssertionError(f"IoU mismatch: {dataset}/{split}/{row['index']}")
                c50 += int(iou >= .5)
                c70 += int(iou >= .7)
                invalid += int(pred is None)
            actual = {"n": len(rows), "correct50": c50, "correct70": c70,
                      "acc50": c50 / max(len(rows), 1), "acc70": c70 / max(len(rows), 1),
                      "invalid": invalid}
            for key, value in actual.items():
                if abs(float(value) - float(expected[key])) > 1e-9:
                    raise AssertionError(f"Metric mismatch {dataset}/{split}/{key}: {value} != {expected[key]}")
            checks[dataset][split] = actual
    report = {"run_dir": str(run_dir), "status": "passed", "metrics": checks}
    atomic_json(run_dir / "independent_verification.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
