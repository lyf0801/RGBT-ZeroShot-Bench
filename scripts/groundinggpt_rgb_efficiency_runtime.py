"""Reuse accepted GroundingGPT inference; move only disk image delivery out of timing."""
import ast
from functools import lru_cache
import inspect
import textwrap

import groundinggpt_runtime as native


def adapted_method():
    tree = ast.parse(textwrap.dedent(inspect.getsource(native.GroundingGPTRuntime.__call__)))
    method = tree.body[0]
    expected_size = ast.parse('with Image.open(path) as im:w,h=im.size').body[0]
    replacements = 0
    for i, statement in enumerate(method.body):
        if ast.dump(statement) == ast.dump(expected_size):
            method.body[i] = ast.parse('w,h=decoded.size').body[0]
            replacements += 1
    if replacements != 1:
        raise ValueError('Native GroundingGPT image-size delivery changed')
    method.args.args.insert(1, ast.arg(arg='decoded'))
    # Leave all native imports, task construction, RNG, generation and parsing intact.
    calls = {'load_image_square': 0, 'postprocess_output': 0}
    for node in ast.walk(method):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in calls:
            name = node.func.id
            slot = 0 if name == 'load_image_square' else 1
            if ast.dump(node.args[slot]) != ast.dump(ast.parse('str(path)', mode='eval').body):
                raise ValueError(f'Native {name} image argument changed')
            node.args[slot] = ast.Name(id='decoded', ctx=ast.Load())
            node.func.id = '_decoded_square' if name == 'load_image_square' else '_decoded_output'
            calls[name] += 1
    if calls != {'load_image_square': 1, 'postprocess_output': 1}:
        raise ValueError(f'Native GroundingGPT helper calls changed: {calls}')
    ast.fix_missing_locations(tree)
    namespace = dict(vars(native), _decoded_square=_decoded_square, _decoded_output=_decoded_output)
    exec(compile(tree, '<groundinggpt_native_inference_with_predecoded_image>', 'exec'), namespace)
    return namespace['__call__'], ast.dump(method)


def helper_ast(name, source):
    tree = ast.parse(textwrap.dedent(source))
    method = tree.body[0]
    expected = ast.parse("image = Image.open(image_file).convert('RGB')").body[0]
    found = 0
    for i, statement in enumerate(method.body):
        if ast.dump(statement) == ast.dump(expected):
            method.body[i] = ast.parse('image = image_file').body[0]
            found += 1
    if found != 1 or method.name != name:
        raise ValueError(f'Author {name} disk delivery changed; audit before measuring')
    ast.fix_missing_locations(tree)
    return tree


@lru_cache(maxsize=2)
def decoded_helper(name):
    # Imported only after the unchanged original constructor has configured LEGO.
    from lego import mm_utils
    original = getattr(mm_utils, name)
    tree = helper_ast(name, inspect.getsource(original))
    namespace = dict(vars(mm_utils))
    exec(compile(tree, f'<author_{name}_with_predecoded_image>', 'exec'), namespace)
    return namespace[name]


def _decoded_square(image, processor):
    return decoded_helper('load_image_square')(image, processor)


def _decoded_output(output, image):
    return decoded_helper('postprocess_output')(output, image)


class Runtime(native.GroundingGPTRuntime):
    __call__, adapted_ast = adapted_method()


def assert_native_parity():
    _, expected = adapted_method()
    if expected != Runtime.adapted_ast or Runtime.__init__ is not native.GroundingGPTRuntime.__init__:
        raise ValueError('GroundingGPT constructor/inference adaptation changed')
    # Validate author helper shapes using source AST, without importing/loading a model.
    source = ast.parse((native.ROOT/'vendor/GroundingGPT/lego/mm_utils.py').read_text())
    for name in ('load_image_square', 'postprocess_output'):
        function = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == name)
        helper_ast(name, ast.unparse(function))
    return dict(native_constructor_reused=True, native_inference_ast_equal_except_disk_delivery=True,
                author_helper_ast_equal_except_disk_delivery=True,
                change='only image open/RGB decode and size lookup use the predecoded RGB image; all padding, native processor, sampling and geometry unchanged')
