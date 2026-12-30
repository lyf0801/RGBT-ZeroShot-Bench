"""Prediction I/O and single-box decoding for the Qwen family."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import tempfile
import time

TASK_PROMPT = 'Locate the object that matches the description "{ref_sentence}" in the image. Report bbox coordinates in JSON format.'
AUTHOR_REC_TASK = 'Locate every object that matches the description "{expression}" in the image. Report bbox coordinates in JSON format.'
PROMPT = TASK_PROMPT
PROMPT_SOURCE = 'single-target adaptation of the public Qwen REC task; units are defined in protocol/decoder'
COORDINATE_SOURCE = 'https://github.com/QwenLM/Qwen3-VL/issues/1616#issuecomment-3408996327'
QWEN3_AUTHOR_PROMPT_SOURCE = 'https://github.com/QwenLM/Qwen3-VL/issues/1721#issuecomment-3471130997'
VERSIONS = {
    '2b': ('Qwen/Qwen3-VL-2B-Instruct', '89644892e4d85e24eaac8bacfd4f463576704203'),
    '4b': ('Qwen/Qwen3-VL-4B-Instruct', 'ebb281ec70b05090aa6165b016eac8ec08e71b17'),
    '8b': ('Qwen/Qwen3-VL-8B-Instruct', '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'),
}
QWEN25_VERSION = ('Qwen/Qwen2.5-VL-7B-Instruct', 'cc594898137f460bfe9f0759e9844b3ce807cfb5')
QWEN25_PROMPT = TASK_PROMPT
QWEN25_PROMPT_SOURCE = PROMPT_SOURCE
QWEN25_AUTHOR_PROMPT_SOURCE = 'https://github.com/QwenLM/Qwen3-VL/issues/991#issuecomment-2747683955'
QWEN2_VERSION = ('Qwen/Qwen2-VL-7B-Instruct', 'eed13092ef92e448dd6875b2a00151bd3f7db0ac')
QWEN35_VERSIONS = {
    '9b': ('Qwen/Qwen3.5-9B', 'c202236235762e1c871ad0ccb60c8ee5ba337b9a', 'qwen3.5-9b', 'qwen35'),
    '0.8b': ('Qwen/Qwen3.5-0.8B', '2fc06364715b967f1860aea9cf38778875588b17', 'qwen3.5-0.8b', 'qwen35_08b'),
}
QWEN38_VERSION = ('Qwen/Qwen3.8-27B', '8c0b3d30f3ae96f5c7f774de704bf0ada83e422a')

def model_spec(family, size):
    common = dict(prompt=PROMPT, prompt_source=PROMPT_SOURCE, coordinate_clause=None,
                  chat_template_kwargs={}, native_processor_defaults=False,
                  coordinate_provenance='verified author-native coordinate definition',
                  coordinate_source=COORDINATE_SOURCE)
    if family == 'qwen3vl' and size in VERSIONS:
        repo, revision = VERSIONS[size]
        return dict(**common, repo=repo, revision=revision,
                    author_prompt_source=QWEN3_AUTHOR_PROMPT_SOURCE,
                    folder='qwen3-vl-' + size + '-instruct', slug='qwen3vl_' + size, patch_size=16,
                    legacy_slug='qwen3vl' if size == '8b' else 'qwen3vl_' + size,
                    model_class='Qwen3VLForConditionalGeneration',
                    coordinate_system='normalized_0_1000_original_image')
    if family == 'qwen25vl' and size == '7b':
        repo, revision = QWEN25_VERSION
        return dict(**common, repo=repo, revision=revision,
                    author_prompt_source=QWEN25_AUTHOR_PROMPT_SOURCE,
                    folder='qwen2.5-vl-7b-instruct', slug='qwen25vl_7b', patch_size=14,
                    legacy_slug='qwen25vl', model_class='Qwen2_5_VLForConditionalGeneration',
                    coordinate_system='model_input_pixels')
    if family == 'qwen2vl' and size == '7b':
        repo, revision = QWEN2_VERSION
        common['coordinate_source'] = 'https://arxiv.org/html/2409.12191v1#S2.SS2.SSS1.Px2'
        return dict(**common, repo=repo, revision=revision,
                    author_prompt_source='No verbatim author REC JSON prompt established; shared benchmark task',
                    folder='qwen2-vl-7b-instruct', slug='qwen2vl_7b', patch_size=14,
                    legacy_slug='qwen2vl', model_class='Qwen2VLForConditionalGeneration',
                    coordinate_system='normalized_0_1000_original_image')
    if family == 'qwen35' and size in QWEN35_VERSIONS:
        repo, revision, folder, legacy_slug = QWEN35_VERSIONS[size]
        common.update(chat_template_kwargs={'enable_thinking': False}, native_processor_defaults=True,
                      coordinate_source='https://github.com/QwenLM/Qwen3.8/discussions/60#discussioncomment-16011145')
        return dict(**common, repo=repo, revision=revision,
                    author_prompt_source='Qwen3-VL task adapted for this benchmark; not a published Qwen3.5 REC evaluator',
                    folder=folder, slug='qwen35_' + size, patch_size=16, legacy_slug=legacy_slug,
                    model_class='AutoModelForImageTextToText', coordinate_system='normalized_0_1000_original_image')
    if family == 'qwen38' and size == '27b':
        repo, revision = QWEN38_VERSION
        common.update(chat_template_kwargs={'enable_thinking': False}, native_processor_defaults=True,
                      coordinate_source='Benchmark convention for Qwen3.8. Native REC units are unverified.',
                      coordinate_provenance='PROJECT CONVENTION normalized0..1000; NOT verified official native REC units')
        return dict(**common, repo=repo, revision=revision,
                    author_prompt_source='No published checkpoint-specific REC prompt or coordinate contract established',
                    folder='qwen3.8-27b', slug='qwen38_27b', patch_size=16, legacy_slug='qwen38',
                    model_class='AutoModelForImageTextToText', coordinate_system='normalized_0_1000_original_image')
    raise ValueError('Unsupported family/size combination: ' + family + '/' + size)

DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
SINGLE_BOX_POLICY = ('Benchmark adapter, not an author-published multi-box reducer: exactly one '
    'box in final JSON, accepting bbox_2d or bbox as equivalent field names because the task does not mandate a key. '
    'A field may contain four numbers or a one-element list of four numbers. '
    'Multiple boxes, including identical or same-label boxes or both aliases, '
    'are invalid. No first-box, union, label selection or GT-IoU oracle. Coordinate units '
    'use the explicit family branch (2.5-VL model-input pixels;2/3-VL and3.5 normalized1000;3.8 normalized1000 benchmark convention with unverified official units), never magnitude guessing. Closed think blocks are removed; '
    'if answer tags exist require one complete answer; otherwise JSON is read from final response.')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def jsonable(value):
    return json.loads(json.dumps(value, default=str, ensure_ascii=False))


def fsync_dir(path):
    fd = os.open(str(path), os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        fsync_dir(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def append_row(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
    stream.flush()
    os.fsync(stream.fileno())


def read_rows(path, repair_torn_tail=False):
    """Only repair an incomplete final JSON line while holding the writer lock."""
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with path.open('r+b' if repair_torn_tail else 'rb') as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                break
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError('Expected an object')
            except (ValueError, UnicodeDecodeError):
                if repair_torn_tail and not line.endswith(b'\n') and not stream.read(1):
                    stream.seek(start)
                    stream.truncate()
                    stream.flush()
                    os.fsync(stream.fileno())
                    break
                raise ValueError(f'Corrupt complete JSONL record: {path} at byte {start}')
            rows.append(row)
            if repair_torn_tail and not line.endswith(b'\n'):
                stream.seek(0, os.SEEK_END)
                stream.write(b'\n')
                stream.flush()
                os.fsync(stream.fileno())
    return rows


@contextmanager
def writer_lock(output):
    """Kernel lock releases on exit/SIGKILL; storage must support flock."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.writer.lock').open('a+', encoding='utf-8') as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            stream.seek(0)
            raise RuntimeError('Another writer owns this exact output: ' + stream.read()) from exc
        owner = dict(host=socket.gethostname(), pid=os.getpid(),
                     acquired_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                     lock='fcntl.flock exclusive nonblocking; no live lock stealing')
        stream.seek(0)
        stream.truncate()
        stream.write(json.dumps(owner) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
        try:
            yield owner
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def portable_file(path, project_root):
    """Existing file or relocated target of a dangling historical home symlink."""
    path, project_root = Path(path), Path(project_root)
    if path.is_file():
        return path
    if path.is_symlink():
        from groundbench_paths import relocated_image
        moved = relocated_image(path)
        if moved is not None:
            return moved
        target = os.readlink(path)
        if target.startswith('../../'):
            candidate = project_root.parents[1] / target[len('../../'):]
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(path)


def image_path(data_root, filename, modality, project_root):
    channel = 'rgb' if modality == 'RGB' else 'ir'
    return portable_file(Path(data_root) / 'rgbtvg/rgbtvg-images/all' / channel / filename,
                         project_root)


def load_image(path, modality):
    """No external resize: original RGB or stored uint8 thermal first-channel repeat3."""
    import numpy as np
    from PIL import Image
    with Image.open(path) as source:
        if modality == 'RGB':
            image = source.convert('RGB')
            pixels = np.asarray(image)
        else:
            pixels = np.asarray(source)
            if pixels.ndim == 3:
                pixels = pixels[..., 0]
            if pixels.ndim != 2 or pixels.dtype != np.uint8:
                raise ValueError(f'Expected uint8 thermal: {pixels.shape}/{pixels.dtype}: {path}')
            pixels = np.ascontiguousarray(np.repeat(pixels[..., None], 3, axis=2))
            image = Image.fromarray(pixels, mode='RGB')
    return image, hashlib.sha256(pixels.tobytes()).hexdigest()


def gt_box(record):
    x, y, w, h = map(float, record[2])
    values = [x, y, x + w, y + h]
    if not all(math.isfinite(v) for v in values) or w <= 0 or h <= 0:
        raise ValueError('Invalid annotation box')
    return values


def sample_identity(record, index, modality):
    return dict(index=index, filename=str(record[0]), caption=str(record[3]),
                modality=modality, gt_xyxy=gt_box(record))


def box_iou(prediction, target):
    if prediction is None:
        return 0.0
    import numpy as np
    p, t = np.asarray(prediction, dtype=np.float32), np.asarray(target, dtype=np.float32)
    extent = np.maximum(np.minimum(p[2:], t[2:]) - np.maximum(p[:2], t[:2]), np.float32(0))
    intersection = np.prod(extent, dtype=np.float32)
    pa = np.prod(np.maximum(p[2:] - p[:2], np.float32(0)), dtype=np.float32)
    ta = np.prod(np.maximum(t[2:] - t[:2], np.float32(0)), dtype=np.float32)
    union = pa + ta - intersection
    return float(intersection / union) if union > 0 else 0.0


def decode_single_box(response, width, height, coordinate_system="normalized_0_1000_original_image", input_width=None, input_height=None):
    """Parse final native JSON once; never select with expression labels or GT."""
    final, scope = str(response), 'whole_final_response'
    if '<think>' in final and '</think>' not in final:
        return dict(pred_xyxy=None, parse_error='unfinished_thinking', native_box_count=0, final_scope=scope)
    if '</think>' in final:
        final = final.rsplit('</think>', 1)[1]
        scope = 'after_last_closed_think'
    if '<think>' in final:
        return dict(pred_xyxy=None, parse_error='unfinished_thinking', native_box_count=0, final_scope=scope)
    if '<answer>' in final or '</answer>' in final:
        import re
        answers = re.findall(r'<answer>(.*?)</answer>', final, flags=re.S)
        if len(answers) != 1 or final.count('<answer>') != 1 or final.count('</answer>') != 1:
            return dict(pred_xyxy=None, parse_error='missing_or_multiple_answer_sections', native_box_count=0, final_scope='answer')
        final, scope = answers[0], 'single_answer_section'
    decoder, position, objects, unsupported_schema = json.JSONDecoder(), 0, [], False
    box_fields = ('bbox_2d', 'bbox')
    def visit_bbox(value, direct=False):
        nonlocal unsupported_schema
        if isinstance(value, dict):
            for field in box_fields:
                if field in value:
                    coordinates = value[field]
                    # The task requests JSON coordinates without a field/schema
                    # suffix. Normalize only explicit bbox aliases and their
                    # singleton container, identically for every checkpoint.
                    if (isinstance(coordinates, list) and coordinates
                            and all(isinstance(item, list) for item in coordinates)):
                        for item in coordinates:
                            objects.append(dict(bbox_2d=item, source_field=field))
                    else:
                        objects.append(dict(bbox_2d=coordinates, source_field=field))
                    if not direct:
                        unsupported_schema = True
            for key, child in value.items():
                if isinstance(child, (dict, list)):
                    # A bbox coordinate list is validated separately; all other
                    # nested structures are outside the native one-layer schema.
                    if key not in box_fields:
                        unsupported_schema = True
                        visit_bbox(child, direct=False)
        elif isinstance(value, list):
            for child in value:
                visit_bbox(child, direct=False)
    while position < len(final):
        if final[position] not in '[{':
            position += 1
            continue
        try:
            block, consumed = decoder.raw_decode(final[position:])
        except json.JSONDecodeError:
            position += 1
            continue
        if isinstance(block, dict):
            visit_bbox(block, direct=True)
        elif isinstance(block, list):
            for item in block:
                if not isinstance(item, dict):
                    unsupported_schema = True
                    visit_bbox(item, direct=False)
                else:
                    visit_bbox(item, direct=True)
        else:
            unsupported_schema = True
        position += consumed  # Count nested bbox keys recursively, never twice.
    # Nonfinite model JSON must remain a miss without breaking durable JSON writes.
    def trace_value(value):
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        if isinstance(value, dict):
            return {k: trace_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [trace_value(v) for v in value]
        return value
    result = dict(pred_xyxy=None, native_box_count=len(objects), native_box_objects=trace_value(objects),
                  final_scope=scope, coordinate_system=coordinate_system)
    if len(objects) != 1:
        return dict(result, parse_error='no_native_bbox_2d' if not objects else 'multiple_native_boxes')
    if unsupported_schema:
        return dict(result, parse_error='unsupported_nested_json_schema')
    coordinates = objects[0]['bbox_2d']
    if (not isinstance(coordinates, list) or len(coordinates) != 4
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in coordinates)):
        return dict(result, parse_error='malformed_bbox_2d')
    x1, y1, x2, y2 = map(float, coordinates)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return dict(result, parse_error='nonfinite_bbox_2d')
    if coordinate_system == 'normalized_0_1000_original_image':
        scale_width, scale_height = 1000, 1000
    elif coordinate_system == 'model_input_pixels':
        if input_width is None or input_height is None or input_width <= 0 or input_height <= 0:
            raise ValueError('Native pixel coordinates require actual positive model input dimensions')
        scale_width, scale_height = input_width, input_height
    else:
        raise ValueError('Unknown native coordinate system: ' + coordinate_system)
    if not (0 <= x1 < x2 <= scale_width and 0 <= y1 < y2 <= scale_height):
        return dict(result, parse_error='out_of_range_or_degenerate_bbox_2d')
    return dict(result, pred_xyxy=[x1 * width / scale_width, y1 * height / scale_height,
                                  x2 * width / scale_width, y2 * height / scale_height],
                coordinate_indices=[x1, y1, x2, y2], parse_error=None)
