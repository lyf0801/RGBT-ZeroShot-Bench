"""Native DeepSeek-VL2 body with only official disk-image delivery moved outside timing."""
import ast
import inspect
import textwrap

import torch
from PIL import Image
import deepseekvl2_runtime as native


def adapted_method():
    tree = ast.parse(textwrap.dedent(inspect.getsource(native.DeepSeekVL2Runtime.__call__)))
    method = tree.body[0]
    expected = ast.parse('from deepseek_vl2.utils.io import load_pil_images\nimages = load_pil_images(conversation)').body
    if [ast.dump(v) for v in method.body[2:4]] != [ast.dump(v) for v in expected]:
        raise ValueError('Native DeepSeek-VL2 image delivery changed; audit before measuring')
    method.body[2:4] = ast.parse('images = [image]').body
    method.args.args.insert(1, ast.arg(arg='image'))
    ast.fix_missing_locations(tree)
    namespace = dict(vars(native))
    exec(compile(tree, '<native_deepseekvl2_without_disk_delivery>', 'exec'), namespace)
    return namespace['__call__'], ast.dump(method)


class Runtime(native.DeepSeekVL2Runtime):
    __call__, adapted_ast = adapted_method()


def assert_native_parity():
    _, expected = adapted_method()
    if expected != Runtime.adapted_ast or Runtime.__init__ is not native.DeepSeekVL2Runtime.__init__:
        raise ValueError('Native DeepSeek-VL2 inference or constructor differs')
    return dict(native_constructor_reused=True, native_inference_ast_equal=True,
                change='only official load_pil_images file delivery replaced with the same decoded RGB PIL')


def image_tensor_parity(runtime, path, decoded, phrase):
    from deepseek_vl2.utils.io import load_pil_images
    conversation = [
        {'role':'<|User|>', 'content':f'<image>\n<|ref|>{phrase}<|/ref|>.', 'images':[str(path)]},
        {'role':'<|Assistant|>', 'content':''}]
    originals = load_pil_images(conversation)
    if originals[0].size != decoded.size or originals[0].tobytes() != decoded.tobytes():
        raise ValueError('Official loader and efficiency RGB pixels differ')
    def process(images):
        return runtime.processor(conversations=conversation, images=images, force_batchify=True, system_prompt='')
    a,b = process(originals),process([decoded])
    if vars(a).keys() != vars(b).keys():
        raise ValueError('Official processor output fields changed')
    shapes={}
    for key in vars(a):
        x,y=getattr(a,key),getattr(b,key)
        if isinstance(x,torch.Tensor):
            if x.dtype!=y.dtype or not torch.equal(x,y):raise ValueError(f'Native tensor differs: {key}')
            shapes[key]=list(x.shape)
        elif x!=y:raise ValueError(f'Native processor metadata differs: {key}')
    return dict(native_processor_tensor_equal=True, original_size=list(decoded.size),
                user_content=conversation[0]['content'], sft_format=a.sft_format, tensor_shapes=shapes)
