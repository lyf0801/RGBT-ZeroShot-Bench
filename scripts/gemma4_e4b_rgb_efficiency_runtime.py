"""Reuse native Gemma RGB; only move disk decoding outside the timer."""
import ast
import copy
import inspect
import textwrap

import torch
from PIL import Image
import gemma4_runtime_zenith as native


def adapted_method():
    tree=ast.parse(textwrap.dedent(inspect.getsource(native.Runtime.__call__)))
    method=tree.body[0]
    expected=ast.parse("with Image.open(path) as original:\n    image = original.convert('RGB')").body[0]
    matches=[i for i,n in enumerate(method.body)
             if ast.dump(n,include_attributes=False)==ast.dump(expected,include_attributes=False)]
    if len(matches)!=1:raise ValueError('Native Gemma disk delivery changed')
    del method.body[matches[0]]
    method.args.args.insert(1,ast.arg(arg='image'))
    ast.fix_missing_locations(tree)
    scope=dict(vars(native))
    exec(compile(tree,'<original_gemma_rgb_without_disk_decode>','exec'),scope)
    return scope['__call__'],copy.deepcopy(method)


class Runtime(native.Runtime):
    __call__,adapted_ast=adapted_method()


def assert_native_parity():
    _,expected=adapted_method()
    if ast.dump(expected)!=ast.dump(Runtime.adapted_ast) or Runtime.__init__ is not native.Runtime.__init__:
        raise ValueError('Native Gemma constructor/inference changed')
    return dict(native_constructor_reused=True,native_inference_ast_equal=True,
        change='only original Image.open/convert moved outside timer; native seeds, peak reset, timing/sync, processor, generation and parser retained')


def image_tensor_parity(runtime,path,image,expression):
    with Image.open(path) as source:original=source.convert('RGB')
    query=native.PROMPT.format(expression=expression)
    def process(img):
        messages=[{'role':'user','content':[{'type':'image','image':img},{'type':'text','text':query}]}]
        return runtime.processor.apply_chat_template(messages,tokenize=True,return_dict=True,
            return_tensors='pt',**native.CHAT)
    a,b=process(original),process(image)
    if set(a)!=set(b) or any(not torch.equal(a[k],b[k]) for k in a):
        raise ValueError('Native Gemma processor tensors differ')
    return dict(native_processor_tensor_equal=True,query=query,original_size=list(image.size),
        tensor_shapes={k:list(v.shape) for k,v in a.items()})
