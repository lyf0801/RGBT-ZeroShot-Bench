#!/usr/bin/env python3
"""Small, auditable adapter around Florence-2's official grounding output."""
import math
import re

STOP = {'a', 'an', 'the', 'at', 'in', 'on', 'of', 'to', 'and', 'or', 'is', 'are', 'with', 'by', 'from'}

TASK = '<CAPTION_TO_PHRASE_GROUNDING>'


def build_prompt(phrase: str) -> str:
    return TASK + str(phrase)


def parse_postprocessed(parsed, width: int, height: int, phrase: str):
    """Choose the official phrase box with the strongest lexical label match."""
    result = parsed.get(TASK, parsed) if isinstance(parsed, dict) else parsed
    boxes = result.get('bboxes', []) if isinstance(result, dict) else []
    if not boxes:
        return {'pred_xyxy': None, 'selected_label': None, 'selected_index': None}
    labels = result.get('labels', [''] * len(boxes))
    wanted = {w for w in re.findall(r"[a-z0-9]+", phrase.lower()) if w not in STOP}
    scored = []
    for i, label in enumerate(labels[:len(boxes)]):
        words = {w for w in re.findall(r"[a-z0-9]+", str(label).lower()) if w not in STOP}
        score = len(wanted & words) / max(len(wanted), 1)
        scored.append((score, len(words), -i, i, str(label)))
    if scored and max(scored)[0] > 0:
        selected = max(scored)[3]
    else:
        selected = 0
    box = [float(v) for v in boxes[selected]]
    if len(box) != 4 or not all(math.isfinite(v) for v in box):
        return {'pred_xyxy': None, 'selected_label': labels[selected] if selected < len(labels) else None,
                'selected_index': selected}
    x1, y1, x2, y2 = box
    x1, x2 = max(0.0, min(float(width), x1)), max(0.0, min(float(width), x2))
    y1, y2 = max(0.0, min(float(height), y1)), max(0.0, min(float(height), y2))
    if x2 <= x1 or y2 <= y1:
        box = None
    return {'pred_xyxy': box, 'selected_label': labels[selected] if selected < len(labels) else None,
            'selected_index': selected}
