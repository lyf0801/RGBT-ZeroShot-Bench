"""Extract the unchanged RGB loader/inference statements, excluding disk I/O."""
import ast
import copy
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoProcessor
from florence2_inputs import prepare_inputs
from florence2_protocol import TASK, build_prompt, parse_postprocessed

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'scripts/evaluate_florence2.py'


def _native_blocks():
    """Use actual evaluator AST nodes, so generation/preparation are not retyped."""
    tree=ast.parse(SOURCE.read_text())
    main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    loop=next(n for n in ast.walk(main) if isinstance(n,ast.For)
              and ast.unparse(n.target)=='index')
    body=loop.body
    start=next(i for i,n in enumerate(body) if isinstance(n,ast.Assign)
               and isinstance(n.targets[0],ast.Tuple)
               and [v.id for v in n.targets[0].elts]==['width','height'])
    end=next(i for i,n in enumerate(body) if isinstance(n,ast.Assign)
             and ast.unparse(n.targets[0])=='pred')
    statements=body[start:end+1]
    # Only omit the progress message for oversized text, with no state change.
    statements=[n for n in statements if not (isinstance(n,ast.If)
                and ast.unparse(n.test)=="input_context['text_truncated']")]
    assignments=[]
    for name in ('processor','model'):
        assignments.append(next(n for n in ast.walk(main) if isinstance(n,ast.Assign)
            and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)
            and n.targets[0].id==name and isinstance(n.value,ast.Call)))
    return assignments,statements


def assert_native_parity():
    loader,body=_native_blocks()
    return dict(native_loader_and_inference_ast_compiled_directly=True,
        original_source=str(SOURCE),
        loader_ast=[ast.dump(n,include_attributes=False) for n in loader],
        inference_ast=[ast.dump(n,include_attributes=False) for n in body],
        exclusions='disk Image.open/convert occurs before timer; oversize progress print only; IoU/serialization after timer',
        no_generation_parser_or_prompt_rewrite=True)


def _function(name,arguments,body,result):
    node=ast.FunctionDef(name=name,
        args=ast.arguments(posonlyargs=[],args=[ast.arg(arg=n) for n in arguments],
                           kwonlyargs=[],kw_defaults=[],defaults=[]),
        body=copy.deepcopy(body)+[ast.Return(value=ast.parse(result,mode='eval').body)],
        decorator_list=[])
    module=ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[]))
    scope=dict(globals())
    exec(compile(module,str(SOURCE),'exec'),scope)
    return scope[name]


_loader,_body=_native_blocks()
_load=_function('native_rgb_load',['args'],_loader,'(processor, model)')
_infer=_function('native_rgb_infer',['args','model','processor','image','rec'],_body,
    "dict(response=text, prompt=prompt, postprocessed=parsed, "
    "selected_label=selection['selected_label'], selected_index=selection['selected_index'], "
    "pred_xyxy=pred, input_context=input_context, original_size=[width,height])")


class Runtime:
    def __init__(self,checkpoint,device):
        from types import SimpleNamespace
        self.args=SimpleNamespace(checkpoint=checkpoint,device=device)
        self.processor,self.model=_load(self.args)

    def __call__(self,image,phrase,index):
        return _infer(self.args,self.model,self.processor,image,[None,None,None,phrase])


def image_tensor_parity(runtime,path,image,caption):
    from PIL import Image
    with Image.open(path) as source:original=source.convert('RGB')
    prompt=build_prompt(caption)
    context=runtime.model.config.text_config.max_position_embeddings
    a,ca=prepare_inputs(runtime.processor,original,prompt,context)
    b,cb=prepare_inputs(runtime.processor,image,prompt,context)
    if ca!=cb or set(a)!=set(b) or any(not torch.equal(a[k],b[k]) for k in a):
        raise ValueError('Original RGB processor inputs differ')
    return dict(native_processor_tensor_equal=True,input_context=ca,
        tensor_shapes={k:list(v.shape) for k,v in a.items()},
        processor_image_size=runtime.processor.image_processor.to_dict()['size'])
