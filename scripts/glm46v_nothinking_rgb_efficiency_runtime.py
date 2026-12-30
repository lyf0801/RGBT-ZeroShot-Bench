"""Compile the retained original RGB loader/inference; deliver decoded RGB."""
import ast
import copy
import hashlib
from pathlib import Path
from types import SimpleNamespace
import time

import torch
from PIL import Image
from transformers import AutoProcessor, Glm4vForConditionalGeneration
import evaluate_glm46v_nothinking as baseline

PROMPT=baseline.PROMPT
decode_boxes=baseline.decode_boxes
SOURCE=Path(baseline.__file__)


def native_blocks():
    tree=ast.parse(SOURCE.read_text())
    main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    loader=next(n for n in ast.walk(main) if isinstance(n,ast.If)
                and ast.unparse(n.test)=='n < len(records) and model is None')
    # Exclude only original audit JSON writes and status printing; keep actual
    # load, strict-key checks, eval, loading conversion and processor load.
    body=[n for n in loader.body if not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
          and isinstance(n.value.func,ast.Name) and n.value.func.id in ('atomic_json','print'))]
    loop=next(n for n in ast.walk(main) if isinstance(n,ast.For)
              and ast.unparse(n.target)=='i' and ast.unparse(n.iter)=='range(n, len(records))')
    start=next(i for i,n in enumerate(loop.body) if isinstance(n,ast.Assign)
               and ast.unparse(n.targets[0])=='(w, h)')
    end=next(i for i,n in enumerate(loop.body) if isinstance(n,ast.Assign)
             and ast.unparse(n.targets[0])=='(pred, error)')
    infer=loop.body[start:end+1]
    prep_end=next(i for i,n in enumerate(infer) if isinstance(n,ast.Assign)
                  and ast.unparse(n.targets[0])=='sample_seed')
    return body,infer,infer[:prep_end]


def compile_function(name,arguments,body,result):
    node=ast.FunctionDef(name=name,args=ast.arguments(posonlyargs=[],args=[ast.arg(arg=n) for n in arguments],
        kwonlyargs=[],kw_defaults=[],defaults=[]),body=copy.deepcopy(body)+[ast.Return(value=ast.parse(result,mode='eval').body)],
        decorator_list=[])
    module=ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[]))
    scope=dict(globals())
    exec(compile(module,str(SOURCE),'exec'),scope)
    return scope[name]


LOADER,INFER,PREPARE=native_blocks()
load=compile_function('native_rgb_load',['a'],LOADER,'(model, processor, loading)')
forward=compile_function('native_rgb_infer',['a','model','processor','image','rec','ds','sp','i'],INFER,
    "dict(prompt=prompt,response=response,sample_seed=sample_seed,grid_thws=grid.tolist() if grid is not None else None,"
    "generated_tokens=generated_tokens,inference_seconds=inference_seconds,pred_xyxy=pred,parse_error=error,thinking_mode='disabled')")
prepare=compile_function('native_rgb_prepare',['a','processor','image','rec'],PREPARE,'(inputs,prompt)')


def assert_native_parity():
    return dict(native_loader_and_inference_ast_compiled_directly=True,
        original_source=str(SOURCE),loader_ast=[ast.dump(n,include_attributes=False) for n in LOADER],
        inference_ast=[ast.dump(n,include_attributes=False) for n in INFER],
        excluded='disk Image.open/convert before timer; audit file writes and printing removed from loader; GT/IoU/serialization after timer',
        no_prompt_generation_seed_or_decoder_rewrite=True)


class Runtime:
    def __init__(self,checkpoint,device):
        self.args=SimpleNamespace(model=checkpoint,device=device)
        self.model,self.processor,self.loading=load(self.args)

    def __call__(self,image,identity):
        return forward(self.args,self.model,self.processor,image,[None,None,None,identity['caption']],
                       identity['dataset'],identity['split'],identity['index'])


def image_tensor_parity(runtime,path,image,caption):
    with Image.open(path) as source:original=source.convert('RGB')
    rec=[None,None,None,caption]
    a,pa=prepare(runtime.args,runtime.processor,original,rec)
    b,pb=prepare(runtime.args,runtime.processor,image,rec)
    if pa!=pb or set(a)!=set(b) or any(not torch.equal(a[k],b[k]) for k in a):
        raise ValueError('Native GLM nonthinking input tensors differ')
    return dict(native_processor_tensor_equal=True,prompt=pa,
        tensor_shapes={k:list(v.shape) for k,v in a.items()},
        rendered_messages=runtime.processor.decode(a['input_ids'][0],skip_special_tokens=False))
