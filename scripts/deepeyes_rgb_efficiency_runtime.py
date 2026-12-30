"""Move only disk RGB decoding outside timing; compile the unchanged native body."""
import ast
import copy
import inspect
import textwrap

import torch
from PIL import Image
import deepeyes_runtime as native


def adapted_method():
    tree = ast.parse(textwrap.dedent(inspect.getsource(native.Runtime.__call__)))
    method = tree.body[0]
    expected = ast.parse("with Image.open(path) as source:\n    image = source.convert('RGB')").body[0]
    if ast.dump(method.body[0], include_attributes=False) != ast.dump(expected, include_attributes=False):
        raise ValueError('Native DeepEyes image delivery changed; audit before measuring')
    method.body = method.body[1:]
    method.args.args.insert(1, ast.arg(arg='image'))
    ast.fix_missing_locations(tree)
    namespace = dict(vars(native))
    exec(compile(tree, '<unchanged_deepeyes_body_without_disk_decode>', 'exec'), namespace)
    return namespace['__call__'], copy.deepcopy(method)


class Runtime(native.Runtime):
    __call__, adapted_ast = adapted_method()


def assert_native_parity():
    method, expected = adapted_method()
    if ast.dump(expected) != ast.dump(Runtime.adapted_ast):
        raise ValueError('Adapted DeepEyes AST changed')
    if Runtime.__init__ is not native.Runtime.__init__:
        raise ValueError('The original DeepEyes constructor must be reused')
    return dict(native_constructor_reused=True, native_inference_ast_equal=True,
                change='only Image.open/convert delivery moved outside timer; path in native chat retained')


def image_tensor_parity(runtime, path, decoded, expression):
    with Image.open(path) as source:
        original = source.convert('RGB')
    if original.size != decoded.size or original.tobytes() != decoded.tobytes():
        raise ValueError('Original decoded RGB pixels differ')
    query = native.task_prompt(expression)
    messages = [{'role': 'user', 'content': [{'type': 'text', 'text': query},
                                          {'type': 'image', 'image': str(path)}]}]
    prompt = runtime.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    def process(image):
        return runtime.processor(text=[prompt], images=[image], padding=True, return_tensors='pt')
    a, b = process(original), process(decoded)
    if a.keys() != b.keys() or any(not torch.equal(a[k], b[k]) for k in a):
        raise ValueError('Native DeepEyes processor tensors differ')
    return dict(native_processor_tensor_equal=True, rendered_chat_prompt=prompt,
                original_size=list(original.size), tensor_shapes={k:list(v.shape) for k,v in a.items()})
