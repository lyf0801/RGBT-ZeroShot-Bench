"""Execute pinned official VisionReasoner box-generation methods verbatim."""
import ast
import json
import math
import re
import types
from pathlib import Path

import torch
from PIL import Image as PILImage


def official_core(root):
    """Load only the official detection methods; optional SAM/YOLO/router are unused.

    No source is edited. The official constructor also loads unused models for
    segmentation/automatic task selection. Explicit detection needs neither.
    """
    source = Path(root) / "vendor/VisionReasoner_zenith/vision_reasoner/models/vision_reasoner_model.py"
    tree = ast.parse(source.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "VisionReasonerModel")
    methods = {node.name: node for node in cls.body if isinstance(node, ast.FunctionDef)}
    template = None
    for node in ast.walk(methods["__init__"]):
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Attribute) and target.attr == "DETECTION_TEMPLATE" for target in node.targets):
            template = ast.literal_eval(node.value)
    if template is None:
        raise ValueError("Pinned official detection template is missing")
    from qwen_vl_utils import process_vision_info
    namespace = dict(torch=torch, re=re, json=json, PILImage=PILImage, process_vision_info=process_vision_info)
    names = ("_generate_model_output", "extract_bbox_points_think")
    selected = ast.Module(body=[methods[name] for name in names], type_ignores=[])
    exec(compile(selected, str(source), "exec"), namespace)
    core = types.SimpleNamespace(resize_size=840, DETECTION_TEMPLATE=template)
    for name in names:
        setattr(core, name, types.MethodType(namespace[name], core))
    return core


class Runtime:
    def __init__(self, checkpoint, device, root=None):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        self.core = official_core(root or Path(__file__).resolve().parents[1])
        model, info = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(checkpoint), torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2", device_map=str(self.device),
            local_files_only=True, output_loading_info=True)
        bad = {key: info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs") if info.get(key)}
        if bad:
            raise RuntimeError(f"Checkpoint did not load strictly: {bad}")
        self.core.reasoning_model = model.eval().requires_grad_(False)
        self.core.processor = AutoProcessor.from_pretrained(str(checkpoint), local_files_only=True, padding_side="left", use_fast=False)
        self.loading = dict(checkpoint=str(checkpoint), loading_info=info, dtype="bfloat16", attention="flash_attention_2",
                            implementation="official AST-extracted detection methods, unchanged")

    def __call__(self, path, query):
        with PILImage.open(path) as source:
            image = source.convert("RGB")
        width, height = image.size
        with torch.inference_mode(), torch.cuda.device(self.device):
            raw, factors = self.core._generate_model_output(image, query, self.core.DETECTION_TEMPLATE)
        boxes, points, thinking, answer = self.core.extract_bbox_points_think(raw, *factors)
        # The official routine rounds coordinates with int(value * scale + .5).
        # Select the first emitted box without inspecting GT or later candidates.
        first = boxes[0] if boxes else None
        valid = (isinstance(first, list) and len(first) == 4 and all(math.isfinite(v) for v in first)
                 and first[0] < first[2] and first[1] < first[3])
        return dict(pred_xyxy=first if valid else None, candidate_boxes=boxes, points=points,
                    response=raw, thinking=thinking, native_answer=answer,
                    parse_error=None if valid else "invalid_first_native_box", processed_size=[840, 840])
