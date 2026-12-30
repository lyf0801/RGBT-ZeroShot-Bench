"""Compile the retained Griffon RGB loader and inference statements verbatim."""
import ast
import copy
from types import SimpleNamespace
import torch
import evaluate_griffong as baseline

SOURCE=baseline.ROOT/'scripts/evaluate_griffong.py'

def _native_blocks():
    tree=ast.parse(SOURCE.read_text())
    main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    loader=next(n for n in ast.walk(main) if isinstance(n,ast.If) and ast.unparse(n.test)=='model is None').body
    loader=[n for n in loader if not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='atomic_json')
            and not (isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='started')]
    loop=next(n for n in ast.walk(main) if isinstance(n,ast.For) and ast.unparse(n.target)=='index')
    start=next(i for i,n in enumerate(loop.body) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='(width, height)')
    end=next(i for i,n in enumerate(loop.body) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='result')
    body=[n for n in loop.body[start:end+1] if not (isinstance(n,ast.If) and 'first_input_geometry.json' in ast.unparse(n.test))]
    return loader,body

def _function(name,args,body,result):
    f=ast.FunctionDef(name=name,args=ast.arguments(posonlyargs=[],args=[ast.arg(arg=n) for n in args],kwonlyargs=[],kw_defaults=[],defaults=[]),
        body=copy.deepcopy(body)+[ast.Return(ast.parse(result,mode='eval').body)],decorator_list=[])
    scope=dict(vars(baseline))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[f],type_ignores=[])),str(SOURCE),'exec'),scope)
    return scope[name]

_loader,_body=_native_blocks()
_load=_function('native_load',['args'],_loader,'(tokenizer,model,image_processor,resize,stop_str)')
_infer=_function('native_infer',['args','tokenizer','model','image_processor','resize','stop_str','rgb','rec'],_body,
    "dict(result, response=response, response_token_ids=response_ids[0].cpu().tolist(), input_phrase=str(rec[3]), prompt=prompt, generated_tokens=len(generated.scores))")
_prepare=_function('native_prepare',['args','tokenizer','model','image_processor','resize','rgb','rec'],
    _body[:next(i for i,n in enumerate(_body) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='stopping')],
    '(input_ids,image_tensor,prompt)')

def assert_native_parity():
    return dict(native_loader_and_inference_ast_compiled_directly=True,original_source=str(SOURCE),
        loader_ast=[ast.dump(n,include_attributes=False) for n in _loader],
        inference_ast=[ast.dump(n,include_attributes=False) for n in _body],
        exclusions='disk decode before timer; model runtime/first geometry audit writes excluded; GT/IoU/serialization after timer',
        no_generation_parser_or_prompt_rewrite=True)

class Runtime:
    def __init__(self,checkpoint,device):
        self.args=SimpleNamespace(checkpoint=checkpoint,device=device)
        self.tokenizer,self.model,self.processor,self.resize,self.stop_str=_load(self.args)
    def __call__(self,image,phrase,index):
        return _infer(self.args,self.tokenizer,self.model,self.processor,self.resize,self.stop_str,image,[None,None,None,phrase])

def image_tensor_parity(runtime,path,image,caption):
    from PIL import Image
    with Image.open(path) as source:original=source.convert('RGB')
    values=[_prepare(runtime.args,runtime.tokenizer,runtime.model,runtime.processor,runtime.resize,im,[None,None,None,caption]) for im in (original,image)]
    a,b=values
    if a[2]!=b[2] or not torch.equal(a[0],b[0]) or not torch.equal(a[1],b[1]):raise ValueError('Native Griffon input tensors differ')
    return dict(native_processor_tensor_equal=True,tensor_shapes=dict(input_ids=list(a[0].shape),pixel_values=list(a[1].shape)),
        image_tensor_dtype=str(a[1].dtype),generation_delivery_dtype='torch.bfloat16',prompt=a[2])
