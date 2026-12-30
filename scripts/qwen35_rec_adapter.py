"""Native Qwen3.5 loading/processor bridge for the single-target evaluation.

The common runner owns annotations, exact-one-box parsing, geometry, IO and
metrics. This module adds no box selection or prompt suffix. It uses existing
read-only dependency overlays and never mutates the checkpoint or environment.
Greedy decoding below is the benchmark's frozen policy, not the model-card
sampling recipe or a claim of an author-published REC evaluator.
"""
from pathlib import Path


TASK_PROMPT = ('Locate the object that matches the description "{ref_sentence}" '
               'in the image. Report bbox coordinates in JSON format.')
CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}
GENERATION_KWARGS = {
    "do_sample": False,
    "num_beams": 1,
    "max_new_tokens": 256,
    "use_cache": True,
}
NATIVE_COORDINATE_SYSTEM = "normalized_0_1000_original_image"
NATIVE_COORDINATE_SOURCE = (
    "https://github.com/QwenLM/Qwen3.8/discussions/60#discussioncomment-16011145"
)
CHECKPOINTS = {
    "9b": ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a", "qwen3.5-9b"),
    "0.8b": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17", "qwen3.5-0.8b"),
}


def dependency_paths(root):
    """Existing Python 3.12 overlays, in their already validated import order."""
    root = Path(root)
    paths = [root / relative for relative in (
        ".venvs/qwen35_zenith/runtime",
        ".venvs/glm46v_zenith/runtime",
        ".venvs/regionreasoner_zenith/runtime",
        ".venvs/egm/lib/python3.12/site-packages",
    )]
    missing = [str(path) for path in paths if not path.is_dir()]
    if missing:
        raise FileNotFoundError("Missing existing Qwen3.5 dependencies: " + ", ".join(missing))
    return paths


def load_processor(checkpoint):
    """Keep the checkpoint-declared native processor and fast image backend."""
    from transformers import AutoProcessor

    # These checkpoints declare Qwen3VLProcessor/Qwen2VLImageProcessorFast.
    # Do not impose the old 2.5/3-VL runner's use_fast=False override on them.
    return AutoProcessor.from_pretrained(str(checkpoint), local_files_only=True)


def messages_for(image, expression, task_template=TASK_PROMPT):
    """Original-size PIL image; verbatim expression; no added task text."""
    if task_template != TASK_PROMPT:
        raise ValueError("Qwen3.5 evaluation requires the frozen common task text")
    if not isinstance(expression, str):
        raise TypeError("The referring expression must be a string")
    return [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": task_template.format(ref_sentence=expression)},
    ]}]


def processor_inputs(processor, image, expression, task_template=TASK_PROMPT):
    """Native direct-tokenization route, with thinking disabled in both forms."""
    messages = messages_for(image, expression, task_template)
    rendered = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        **CHAT_TEMPLATE_KWARGS,
    )
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt", **CHAT_TEMPLATE_KWARGS,
    )
    return inputs, rendered


def normalize_loading_info(info):
    """Transformers 5 diagnostics contain sets; preserve all fields as JSON."""
    if isinstance(info, dict):
        return {key: normalize_loading_info(value) for key, value in info.items()}
    if isinstance(info, set):
        return sorted(normalize_loading_info(value) for value in info)
    if isinstance(info, (list, tuple)):
        return [normalize_loading_info(value) for value in info]
    return info


def load_model(checkpoint, device):
    """Load native BF16 weights with SDPA and reject loading discrepancies.

    dtype='auto' follows the checkpoint's BF16 declaration while retaining the
    native implementation's internal precision logic. No model-wide dtype cast
    or model-source compatibility patch is applied.
    """
    from transformers import AutoModelForImageTextToText

    model, info = AutoModelForImageTextToText.from_pretrained(
        str(checkpoint), local_files_only=True, dtype="auto",
        device_map={"": str(device)}, attn_implementation="sdpa",
        output_loading_info=True,
    )
    info = normalize_loading_info(info)
    bad = {key: info.get(key) for key in (
        "missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"
    ) if info.get(key)}
    if bad:
        raise RuntimeError("Strict native Qwen3.5 checkpoint loading failed: " + repr(bad))
    model.eval().requires_grad_(False)
    return model, info


def loading_record(model, info):
    """Extra metadata for the caller's durable loading-verification record."""
    return {
        "loading_info": normalize_loading_info(info),
        "model_class": type(model).__name__,
        "dtype": str(model.dtype),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "attention": model.config._attn_implementation,
        "native_ignored_unexpected_key_patterns": list(
            getattr(model, "_keys_to_ignore_on_load_unexpected", None) or []
        ),
        "quantization": False,
        "cpu_offload": False,
        "model_wide_dtype_cast": False,
    }
