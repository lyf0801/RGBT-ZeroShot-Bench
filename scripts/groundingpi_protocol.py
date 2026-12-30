"""Adapter to GroundingPI's unmodified official referring-box client contract."""
import base64
import json
import mimetypes
from pathlib import Path
import sys
import unicodedata
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'vendor/GroundingPI'))
from grounding_pi.client import parse_response
from grounding_pi.protocol import build_refer_bbox_prompt, canonicalize_phrase


def prepare_phrase(raw):
    # Same compatibility fix as GroundAnything: preserve words, punctuation,
    # ordinary whitespace and the original caption; retain official validation.
    chars, previous = [], False
    for char in raw:
        control = unicodedata.category(char) == 'Cc' and char.isspace()
        if not control or not previous:
            chars.append(' ' if control else char)
        previous = control
    return canonicalize_phrase(''.join(chars))


def infer_one(base_url, image_path, phrase, max_tokens=4096, timeout=900):
    path = Path(image_path)
    mime = mimetypes.guess_type(path.name)[0]
    if mime not in {'image/jpeg', 'image/png', 'image/webp'}:
        raise ValueError(f'Unsupported image type: {path}')
    body = dict(model='groundingpi', temperature=0, max_tokens=max_tokens,
                skip_special_tokens=False, spaces_between_special_tokens=False,
                messages=[dict(role='user', content=[
                    dict(type='image_url', image_url=dict(url=f'data:{mime};base64,' +
                         base64.b64encode(path.read_bytes()).decode('ascii'))),
                    dict(type='text', text=build_refer_bbox_prompt(phrase))])])
    request = Request(base_url.rstrip('/') + '/chat/completions',
                      data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    # Local endpoints must bypass the cluster's HTTP proxy.
    with build_opener(ProxyHandler({})).open(request, timeout=timeout) as response:
        result = parse_response(json.load(response), task='bbox')
    boxes = [list(box) for pred in result.predictions for box in (pred.coordinates or ())] if result.valid else []
    return dict(raw_answer=result.raw_output, finish_reason=result.finish_reason,
                parse_error=result.parse_error, usage=result.usage,
                all_normalized_boxes=boxes, normalized_box=boxes[0] if boxes else None)


def pixel_box(coords, width, height):
    # Exactly grounding_pi.client.visualize: canonical 0..999 -> pixel endpoints.
    if coords is None:
        return None
    return [v / 999 * (width - 1 if i % 2 == 0 else height - 1) for i, v in enumerate(coords)]
