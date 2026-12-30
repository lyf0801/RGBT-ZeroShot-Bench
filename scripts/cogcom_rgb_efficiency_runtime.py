"""Efficiency-only decoded-PIL adapter for the unchanged accepted SAT runtime."""
import ast
import inspect
import textwrap
import time
import torch
from PIL import Image
from cogcom_runtime_zenith import Runtime as AcceptedRuntime, PROMPT, parse_boxes


class Runtime(AcceptedRuntime):
    def __call__(self, image, phrase, path):
        width, height = image.size
        query = PROMPT.format(phrase=phrase)
        # Same new_prompt that official chat constructs for a fresh RGB image.
        prompt = self.text_processor.history_to_prompt(history=None, query=query)
        ids = self.text_processor(prompt)['input_ids']
        context_tokens = ids.shape[-1]
        if context_tokens >= 2048:
            return dict(response='', official_history=[], prompt=query,
                original_size=[width, height], vision_size=[490, 490], context_tokens=context_tokens,
                pred_xyxy=None, candidate_boxes=[], normalized_boxes=[],
                invalid_reason='official 2048 total-token context exceeded; no silent truncation')
        torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        vision_calls = []
        def record_official_processor(frame):
            processed = self.image_processor(frame)
            vision_calls.append(dict(source_size=list(frame.size),
                tensor_shape=list(processed['image'].shape)))
            return processed
        with torch.no_grad():
            response, history, cache_image = self.chat(str(path), self.model, self.text_processor,
                record_official_processor, self.cross_image_processor, query,
                history=None, image=image, max_length=2048, top_p=0.4, top_k=1,
                temperature=0.8, repetition_penalty=1.2,
                invalid_slices=self.text_processor.invalid_slices,
                no_prompt=False, add_preprompt=False, parse_result=False)
        torch.cuda.synchronize(self.device)
        result = parse_boxes(response, width, height)
        return dict(response=response, official_history=history, prompt=query,
            original_size=[width, height], vision_size=[490, 490],
            vision_calls=vision_calls,
            context_tokens=context_tokens, generation_seconds=time.perf_counter()-started,
            process_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
            process_peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device),
            **result)


def assert_native_parity():
    native = ast.parse(textwrap.dedent(inspect.getsource(AcceptedRuntime.__call__))).body[0]
    adapted = ast.parse(textwrap.dedent(inspect.getsource(Runtime.__call__))).body[0]
    expected = ast.parse("import torch\nfrom PIL import Image\nwith Image.open(path) as original:\n    image = original.convert('RGB')").body
    if [ast.dump(x,include_attributes=False) for x in native.body[:3]] != [ast.dump(x,include_attributes=False) for x in expected]:
        raise ValueError('Accepted CogCoM image-delivery block changed')
    native.body=native.body[3:]
    native.args=adapted.args
    if ast.dump(native,include_attributes=False)!=ast.dump(adapted,include_attributes=False):
        raise ValueError('CogCoM efficiency inference differs from accepted RGB AST')
    if Runtime.__init__ is not AcceptedRuntime.__init__:
        raise ValueError('Original SAT constructor must be reused')
    return dict(inference_ast_equal_after_image_delivery=True,original_constructor_reused=True,
                source_image_path_preserved_for_native_chat=True)


def image_tensor_parity(runtime,path,decoded_image,expression):
    with Image.open(path) as source:
        original=source.convert('RGB')
    shapes={}
    def compare(a,b,key):
        if isinstance(a,torch.Tensor):
            if not isinstance(b,torch.Tensor) or a.dtype!=b.dtype or not torch.equal(a,b):
                raise ValueError(f'Native input tensor mismatch: {key}')
            shapes[key]=list(a.shape)
        elif isinstance(a,dict):
            if a.keys()!=b.keys(): raise ValueError(key)
            for k in a: compare(a[k],b[k],key+'.'+k)
        elif isinstance(a,(tuple,list)):
            if type(a)!=type(b) or len(a)!=len(b): raise ValueError(key)
            for i,(x,y) in enumerate(zip(a,b)): compare(x,y,f'{key}.{i}')
        elif a!=b: raise ValueError(key)
    compare(runtime.image_processor(original),runtime.image_processor(decoded_image),'vision')
    if runtime.cross_image_processor is not None:
        compare(runtime.cross_image_processor(original),runtime.cross_image_processor(decoded_image),'cross_vision')
    prompt=runtime.text_processor.history_to_prompt(history=None,query=PROMPT.format(phrase=expression))
    compare(runtime.text_processor(prompt),runtime.text_processor(prompt),'text')
    return shapes
