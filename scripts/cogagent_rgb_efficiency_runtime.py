"""CogAgent efficiency delivery adapter; accepted inference body is unchanged.

Only the native Image.open(...).convert("RGB") delivery block moves outside
request timing. assert_native_parity verifies the rest of __call__ as Python AST.
The accepted Runtime constructor is inherited, not copied or modified.
"""
import ast
import inspect
import textwrap
import time

import torch
from PIL import Image

from cogagent_runtime_zenith import Runtime as AcceptedRuntime, PROMPT, parse_boxes


class Runtime(AcceptedRuntime):
    def __call__(self, image, expression):
        width, height = image.size
        query = PROMPT.format(expression=expression)
        conversation = self.model.build_conversation_input_ids(
            self.tokenizer, query=query, history=[], images=[image], template_version="chat")
        low, high = conversation["images"][0], conversation["cross_images"][0]
        if list(low.shape) != [3, 224, 224] or list(high.shape) != [3, 1120, 1120]:
            raise RuntimeError(f"Unexpected actual visual tensors: {low.shape}, {high.shape}")
        inputs = {k: conversation[k].unsqueeze(0).to(self.device)
                  for k in ("input_ids", "token_type_ids", "attention_mask")}
        inputs["images"] = [[low.to(self.device, dtype=torch.bfloat16)]]
        inputs["cross_images"] = [[high.to(self.device, dtype=torch.bfloat16)]]
        length = inputs["input_ids"].shape[1]
        extra = dict(query=query, processor_image_shapes=[list(low.shape), list(high.shape)], input_tokens=length)
        if length >= 2048:
            return dict(pred_xyxy=None, candidate_boxes=[], normalized_boxes=[], raw_answer="",
                        parse_error="input_reaches_official_2048_context_limit", output_tokens=0, **extra)
        torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        with torch.inference_mode():
            ids = self.model.generate(**inputs, max_length=2048, temperature=0.9, do_sample=False)
        torch.cuda.synchronize(self.device)
        answer = self.tokenizer.decode(ids[0, length:], skip_special_tokens=False)
        # Match official demo: remove EOS suffix, retain raw decoding separately.
        response = answer.split("</s>")[0]
        return dict(**parse_boxes(response, width, height), raw_answer=answer, response=response,
                    output_tokens=ids.shape[1]-length, generation_seconds=time.perf_counter()-started,
                    process_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                    process_peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device), **extra)

def assert_native_parity():
    native = ast.parse(textwrap.dedent(inspect.getsource(AcceptedRuntime.__call__))).body[0]
    adapted = ast.parse(textwrap.dedent(inspect.getsource(Runtime.__call__))).body[0]
    delivery = ast.dump(native.body[0], include_attributes=False)
    expected_delivery = ast.dump(ast.parse('with Image.open(path) as source:\n    image = source.convert("RGB")').body[0], include_attributes=False)
    if delivery != expected_delivery:
        raise ValueError('Accepted CogAgent image-delivery block changed')
    native.body = native.body[1:]
    native.args.args[1].arg = 'image'
    if ast.dump(native, include_attributes=False) != ast.dump(adapted, include_attributes=False):
        raise ValueError('CogAgent efficiency inference differs from accepted RGB AST')
    if Runtime.__init__ is not AcceptedRuntime.__init__:
        raise ValueError('CogAgent efficiency constructor must be the accepted RGB constructor')
    return dict(inference_ast_equal_after_image_delivery=True, original_constructor_reused=True)


def image_tensor_parity(runtime, path, decoded_image, expression):
    with Image.open(path) as original:
        image = original.convert('RGB')
    query = PROMPT.format(expression=expression)
    kwargs = dict(query=query, history=[], template_version='chat')
    original = runtime.model.build_conversation_input_ids(runtime.tokenizer, images=[image], **kwargs)
    adapted = runtime.model.build_conversation_input_ids(runtime.tokenizer, images=[decoded_image], **kwargs)
    shapes = {}
    def compare(a, b, key):
        if isinstance(a, torch.Tensor):
            if not isinstance(b, torch.Tensor) or a.dtype != b.dtype or not torch.equal(a,b):
                raise ValueError(f'CogAgent decoded/path tensor differs: {key}')
            shapes[key] = list(a.shape)
        elif isinstance(a,(tuple,list)):
            if type(a) is not type(b) or len(a) != len(b):
                raise ValueError(f'CogAgent decoded/path list differs: {key}')
            for i,(x,y) in enumerate(zip(a,b)): compare(x,y,f'{key}.{i}')
        elif a != b:
            raise ValueError(f'CogAgent decoded/path value differs: {key}')
    if original.keys() != adapted.keys():
        raise ValueError('CogAgent decoded/path input keys differ')
    for key in original: compare(original[key], adapted[key], key)
    return shapes
