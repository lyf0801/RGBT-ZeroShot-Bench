"""Official ObjEmbed REC runtime, caching independent RGB object embeddings."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import torch
from transformers import AutoProcessor
from objembed_protocol import text_prompt,image_prompt,score_candidates
from rexseek_resume import atomic_json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'vendor/ObjEmbed'))
from vendor.ObjEmbed.models.qwen3vl_objembed import ObjectEmbed
from vendor.ObjEmbed.models.vision_process import process_vision_info


def load_detector(device='cpu'):
    from generate_proposal import SimpleYOLOWorldDetector
    model=SimpleYOLOWorldDetector(backbone_size='base',prompt_dim=768,num_prompts=256,num_proposals=100)
    state=torch.load(ROOT/'checkpoints/wedetect-base-uni/wedetect_base_uni.pth',map_location='cpu',weights_only=False)
    for key in list(state):
        if 'backbone' in key:
            state[key.replace('backbone.image_model.model.','backbone.')]=state.pop(key)
    for key in list(state):
        if 'bbox_head' in key:
            new=key.replace('bbox_head.head_module.','bbox_head.')
            new=new.replace('0.2.','0.6.').replace('1.2.','1.6.').replace('2.2.','2.6.')
            new=new.replace('1.bn','4').replace('1.conv','3').replace('0.bn','1').replace('0.conv','0')
            state[new]=state.pop(key)
    info=model.load_state_dict(state,strict=False)
    # Official non-strict load can leave unrelated training-only keys. Missing
    # model tensors are never accepted; unexpected keys are recorded explicitly.
    allowed={'backbone.norm.weight','backbone.norm.bias','backbone.head.weight','backbone.head.bias'}
    if info.missing_keys or set(info.unexpected_keys)!=allowed:
        raise ValueError(f'Missing proposer tensors: {info}')
    return model.eval().to(device),dict(missing_keys=info.missing_keys,unexpected_keys=info.unexpected_keys)



class ObjEmbedRuntime:
    def __init__(self,checkpoint,output,device):
        self.output,self.device=output,device
        self.detector,det_info=load_detector(device)
        self.processor=AutoProcessor.from_pretrained(checkpoint,local_files_only=True)
        self.model,info=ObjectEmbed.from_pretrained(checkpoint,torch_dtype=torch.bfloat16,
            attn_implementation='flash_attention_2',local_files_only=True,output_loading_info=True)
        if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
            raise ValueError(f'ObjEmbed checkpoint mismatch: {info}')
        if any(v.is_meta for v in self.model.parameters()):raise ValueError('Unresolved model parameters')
        tok=self.processor.tokenizer
        self.object_id=tok.convert_tokens_to_ids('<object>')
        self.local_text_id=tok.convert_tokens_to_ids('<local_text>')
        self.global_id=tok.convert_tokens_to_ids('<global>') if self.model.use_global_caption else None
        self.global_text_id=tok.convert_tokens_to_ids('<global_text>') if self.model.use_global_caption else None
        ids=[self.object_id,self.local_text_id,self.global_id,self.global_text_id]
        if any(v==tok.unk_token_id for v in ids if v is not None):raise ValueError('Missing native special token')
        self.model.model.object_token_id=self.object_id
        self.model.eval().to(device)
        atomic_json(output/'model_runtime.json',dict(loading_info=info,detector_loading_info=det_info,
            parameter_count=sum(p.numel() for p in self.model.parameters()),
            image_processor=self.processor.image_processor.to_dict(),
            token_ids=dict(object=self.object_id,local_text=self.local_text_id,
                           global_image=self.global_id,global_text=self.global_text_id),
            use_two_tokens=self.model.use_two_tokens,use_global_caption=self.model.use_global_caption,
            precision='official BF16 ObjEmbed/ROI coordinates, FP32 proposer and returned proposal boxes',
            image_embedding_cache='raw BF16 objects and native sigmoid-FP32 quality; no image/query joint encoding'))

    def image_features(self,image,filename,source_path):
        key=hashlib.sha256(filename.encode()).hexdigest()
        cache=self.output/'image_embedding_cache'/f'{key}.pt'
        stat=source_path.stat()
        identity=dict(filename=filename,width=image.width,height=image.height,
                      image_size_bytes=stat.st_size,image_mtime_ns=stat.st_mtime_ns)
        if cache.exists():
            saved=torch.load(cache,map_location='cpu',weights_only=True)
            if saved['identity']!=identity:raise ValueError(f'Cached RGB changed: {filename}')
            n=len(saved['boxes'])
            if saved['object_embeddings'].shape[0]!=n or saved['quality'].numel()!=n:
                raise ValueError('Corrupt object embedding cache dimensions')
            return saved
        with torch.inference_mode():
            boxes=self.detector([str(source_path)])[0]['bboxes'].float().cpu().tolist()
            if not boxes:
                return dict(identity=identity,boxes=[],object_embeddings=torch.empty(0),quality=torch.empty(0),input_shapes={})
            messages=[{'role':'user','content':[{'type':'image','image':copy.deepcopy(image)},
                {'type':'text','text':image_prompt(len(boxes),self.model.use_two_tokens)}]}]
            images,videos=process_vision_info(messages,image_patch_size=16)
            inputs=self.processor(text=[self.processor.apply_chat_template(messages,tokenize=False).strip()],
                images=images,videos=videos,return_tensors='pt',padding=True,do_resize=False).to(self.device)
            if int((inputs.input_ids==self.object_id).sum())!=2*len(boxes):
                raise ValueError('Expected two native object tokens per proposal')
            pred=self.model(**inputs,bboxes=[torch.tensor(boxes).to(self.device).to(self.model.dtype)],
                ori_shapes=[image.size],bboxes_id=self.object_id,global_id=self.global_id,
                local_text_id=self.local_text_id,global_text_id=self.global_text_id)
            saved=dict(identity=identity,boxes=boxes,
                object_embeddings=pred['object_embeddings'].detach().cpu(),
                quality=pred['objness'].sigmoid().float().detach().cpu(),
                input_shapes={k:list(v.shape) for k,v in inputs.items()})
        cache.parent.mkdir(parents=True,exist_ok=True)
        temp=cache.with_suffix('.pt.tmp')
        with temp.open('wb') as stream:
            torch.save(saved,stream);stream.flush();os.fsync(stream.fileno())
        temp.replace(cache)
        return saved

    def __call__(self,image,filename,expression,source_path):
        saved=self.image_features(image,filename,source_path)
        boxes=saved['boxes']
        if not boxes:
            return dict(candidate_boxes=[],candidate_scores=[],selected_index=None,input_shapes={})
        messages=[{'role':'user','content':[{'type':'text','text':text_prompt(expression)}]}]
        inputs=self.processor(text=[self.processor.apply_chat_template(messages,tokenize=False).strip()],
            return_tensors='pt',padding=True,do_resize=False).to(self.device)
        if int((inputs.input_ids==self.local_text_id).sum())!=1:
            raise ValueError('Expected one local text token')
        with torch.inference_mode():
            query=self.model(text_processed=inputs,global_id=self.global_id,
                local_text_id=self.local_text_id,global_text_id=self.global_text_id)['local_text_embeddings']
            scores,semantic=score_candidates(query,saved['object_embeddings'].to(self.device),
                saved['quality'],self.model.logit_log_scale,self.model.logit_bias)
            index=int(torch.argmax(scores).item())
        return dict(candidate_boxes=boxes,candidate_scores=scores.tolist(),selected_index=index,
            semantic_scores=semantic.tolist(),localization_quality=saved['quality'].flatten().tolist(),
            input_shapes=saved['input_shapes'],text_input_shapes={k:list(v.shape) for k,v in inputs.items()})
