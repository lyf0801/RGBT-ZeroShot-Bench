"""EGM's official qwen3 prompt, generation settings, parser and box remap.

Ported from NVlabs/EGM, verl/scripts/sglang_infer.{sh,py}, revision
cdadfdbb32740bfa0d41e6865201ae1462f09dd6 (Apache-2.0).
Keep the permissive parsing order, rounding and clipping identical to upstream.
"""
import math
import re

PROMPT_TEMPLATE = "Locate {sent}, output its bbox coordinates using JSON format"
SAMPLING = dict(temperature=0.0, top_p=1.0, presence_penalty=0.0,
                top_k=20, repetition_penalty=1.0)
NUMBER = r"[+-]?(?:\d*\.\d+|\d+)(?:[eE][+-]?\d+)?"
QUAD = r"\[\s*" + r"\s*,\s*".join([f"({NUMBER})"] * 4) + r"\s*\]"


def parse_box(text):
    """Upstream: first bbox_2d; else first numeric quad; else last four numbers."""
    if not isinstance(text, str):
        return None, "nontext"
    for pattern, route in ((r'"bbox_2d"\s*:\s*' + QUAD, "bbox_2d"),
                           (QUAD, "quad")):
        match = re.search(pattern, text, flags=re.S)
        if match:
            return [float(match.group(i)) for i in range(1, 5)], route
    numbers = re.findall(NUMBER, text, flags=re.S)
    if len(numbers) >= 4:
        return list(map(float, numbers[-4:])), "last_four_numbers"
    return None, "unparseable"


def scale_bbox(bbox, w, h):
    # Exact upstream implementation; division is by 1000, not 999.
    cleaned = []
    for v in bbox:
        v = float(v)
        if not math.isfinite(v):
            v = 0.0
        cleaned.append(max(0.0, min(v, 1000.0)))
    x1, y1, x2, y2 = cleaned
    x1 = round(x1 * w / 1000.0); x2 = round(x2 * w / 1000.0)
    y1 = round(y1 * h / 1000.0); y2 = round(y2 * h / 1000.0)
    x1 = max(0, min(x1, w - 1)); x2 = max(0, min(x2, w - 1))
    y1 = max(0, min(y1, h - 1)); y2 = max(0, min(y2, h - 1))
    if x1 == x2 and w > 1:
        x2 = min(x1 + 1, w - 1)
    if y1 == y2 and h > 1:
        y2 = min(y1 + 1, h - 1)
    return [float(x1), float(y1), float(x2), float(y2)]
