"""Retained GLIP RGB operations; only decoded image delivery and IoU are separated."""
import ast
import copy
import inspect
import textwrap
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
import eval_glip_zeroshot as native
from mmcv.transforms import Compose
from mmdet.registry import MODELS
from mmdet.utils import register_all_modules
from rgbt_glip.data import LoadRGBTImageFromFile, parse_groundbench_record
from rgbt_glip.metric import RGBTGroundingMetric
from glip_pipeline import pipeline

SOURCE = Path(native.__file__).parent
ROOT = SOURCE.parents[1]


def compile_native(method, name, changes):
    tree=ast.parse(textwrap.dedent(inspect.getsource(method)))
    node=tree.body[0]
    node.decorator_list=[]
    changes(node)
    node.name=name
    scope=dict(method.__globals__)
    exec(compile(ast.fix_missing_locations(tree),inspect.getsourcefile(method),'exec'),scope)
    return scope[name]


def decoded_delivery(node):
    assert len(node.body)>=2 and all(isinstance(n,ast.With) for n in node.body[:2])
    assert 'Image.open' in ast.unparse(node.body[0]) and 'Image.open' in ast.unparse(node.body[1])
    node.body=node.body[2:]
    node.args.args.extend([ast.arg(arg='rgb'),ast.arg(arg='thermal')])


def exclude_scoring(node):
    class IoUOutside(ast.NodeTransformer):
        count=0
        def visit_Call(self,value):
            if isinstance(value.func,ast.Name) and value.func.id=='groundbench_iou':
                self.count+=1
                return ast.copy_location(ast.Constant(value=0.),value)
            return self.generic_visit(value)
    rewrite=IoUOutside()
    rewrite.visit(node)
    assert rewrite.count==1


deliver=compile_native(LoadRGBTImageFromFile.transform,'deliver_decoded',decoded_delivery)
select=compile_native(RGBTGroundingMetric.process,'select_without_iou',exclude_scoring)


def assert_native_parity():
    return dict(native_loader='MODELS.build(native.make_config(...).model); original strict checkpoint loader',
        native_constructor_reused=True,native_inference_operations_reused=True,
        native_pipeline=pipeline(800,1333,False),
        native_loader_transform_ast=ast.dump(ast.parse(textwrap.dedent(inspect.getsource(LoadRGBTImageFromFile.transform))),include_attributes=False),
        native_selection_ast=ast.dump(ast.parse(textwrap.dedent(inspect.getsource(RGBTGroundingMetric.process))),include_attributes=False),
        changes='two disk Image.open blocks delivered before timer; native metric IoU only computed after timer; all other original operations retained')


def decoded_pair(path):
    with Image.open(path[0]) as source:rgb=np.asarray(source.convert('RGB'))
    with Image.open(path[1]) as source:thermal=np.asarray(source)
    return rgb,thermal


class Runtime:
    def __init__(self,checkpoint,device):
        torch.set_num_threads(4)
        torch.manual_seed(42)
        register_all_modules(init_default_scope=True)
        import rgbt_glip.zeroshot
        args=SimpleNamespace(short_edge=800,max_edge=1333,batch_size=1,log_interval=20,
            workers=2,model_size='l',bert_path=ROOT/'checkpoints/bert-base-uncased')
        self.cfg=native.make_config(args)
        # MM model construction may modify nested config objects; the retained
        # resolved_config.py was written before construction as well.
        self.initial_config=copy.deepcopy(self.cfg.to_dict())
        self.model=MODELS.build(self.cfg.model)
        self.audit=self.model.load_rgbt_checkpoint(checkpoint,write_audit=False)
        assert self.audit['source_kind']=='single_rgb_glip'
        assert not any(self.audit[k] for k in ('missing','unexpected','shape_mismatch'))
        self.model.requires_grad_(False).eval().to(device)
        self.model.set_input_mode('rgb')
        self.loader=LoadRGBTImageFromFile()
        self.tail=Compose(pipeline(800,1333,False)[1:])
        self.metric=RGBTGroundingMetric()

    def raw_record(self,identity,path):
        x1,y1,x2,y2=identity['gt_xyxy']
        rec=[identity['filename'],dict(width=identity['width'],height=identity['height']),
             [x1,y1,x2-x1,y2-y1],identity['caption']]
        result=parse_groundbench_record(rec,identity['index'],path[0].parent,path[1].parent)
        result.update(img_path=str(path[0]),img_path2=str(path[1]))
        return result

    def prepare(self,image,path,identity):
        record=self.raw_record(identity,path)
        record=deliver(self.loader,record,*image)
        result=self.tail(record)
        return {k:[v] for k,v in result.items()}

    @torch.no_grad()
    def __call__(self,image,path,identity):
        batch=self.prepare(image,path,identity)
        outputs=self.model.test_step(batch)
        select(self.metric,batch,outputs)
        result=self.metric.results.pop()
        return dict(pred_xyxy=result['bbox_pred'],score=result['score'],
                    expression=result['expression'],input_shapes={'paired_inputs':list(batch['inputs'][0].shape)})


def image_tensor_parity(runtime,path,image,identity):
    import copy
    native_result=runtime.loader(runtime.raw_record(identity,path))
    original=runtime.tail(native_result)
    current=runtime.prepare(image,path,identity)
    assert torch.equal(original['inputs'],current['inputs'][0])
    def compare(a,b):
        if hasattr(a,'tensor'):
            return hasattr(b,'tensor') and compare(a.tensor,b.tensor)
        if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
        if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
        if isinstance(a,dict):return a.keys()==b.keys() and all(compare(a[k],b[k]) for k in a)
        if isinstance(a,(list,tuple)):return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
        return a==b
    assert compare(original['data_samples'].to_dict(),current['data_samples'][0].to_dict())
    with torch.no_grad():
        a=runtime.model.data_preprocessor({k:[v] for k,v in original.items()},False)
        b=runtime.model.data_preprocessor(current,False)
        assert torch.equal(a['inputs'],b['inputs'])
        _,prompt,spans,entities=runtime.model.get_tokens_and_prompts(identity['caption'])
    return dict(native_processor_tensor_equal=True,tensor_shapes={'tensor_shapes':{
        'paired_before_pad':list(original['inputs'].shape),'paired_after_pad':list(a['inputs'].shape)}},
        original_prompt=prompt,original_positive_spans=spans,original_entities=entities)
