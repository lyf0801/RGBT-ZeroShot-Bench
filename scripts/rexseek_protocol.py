"""Strict parser for the official RexSeek object-index response format."""
import re


def parse_object_indices(response: str, count: int):
    text = str(response or "")
    if "There is no such thing in this image" in text:
        return []
    matches = re.findall(r"<ground>.*?</ground>\s*<objects>(.*?)</objects>", text, re.I | re.S)
    if not matches:
        matches = re.findall(r"<objects>(.*?)</objects>", text, re.I | re.S)
    if not matches:
        return []
    indices = []
    for token in re.findall(r"<obj(\d+)>", matches[0], re.I):
        idx = int(token)
        if 0 <= idx < count and idx not in indices:
            indices.append(idx)
    return indices


def indices_to_box(indices, candidate_boxes):
    boxes = [candidate_boxes[i] for i in indices if 0 <= i < len(candidate_boxes)]
    if not boxes:
        return None
    # The benchmark expects one box. Preserve the official multi-instance output
    # by enclosing selected proposals in their tight union.
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]
