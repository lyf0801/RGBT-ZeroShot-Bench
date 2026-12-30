"""Official WeDetect-Base-Uni + WeDetect-Ref-4B single-forward inference."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import torch
from transformers import AutoProcessor
from wedetect_protocol import build_prompt
from rexseek_resume import atomic_json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'vendor/WeDetect'))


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


class WeDetectRuntime:
    def __init__(self,checkpoint,output,device):
        from wedetect_ref.models.qwen3vl_referring import Qwen3VLGroundingForConditionalGeneration
        self.output,self.device=output,device
        self.detector,det_info=load_detector(device)
        self.processor=AutoProcessor.from_pretrained(checkpoint,local_files_only=True)
        self.model,info=Qwen3VLGroundingForConditionalGeneration.from_pretrained(checkpoint,
            torch_dtype=torch.bfloat16,attn_implementation='flash_attention_2',
            local_files_only=True,output_loading_info=True)
        if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
            raise ValueError(f'Ref checkpoint mismatch: {info}')
        self.token=self.processor.tokenizer.convert_tokens_to_ids('<object>')
        if self.token==self.processor.tokenizer.unk_token_id:
            raise ValueError('Missing <object> token')
        self.model.model.object_token_id=self.token
        self.model.eval().to(device)
        atomic_json(output/'model_runtime.json',dict(loading_info=info,detector_loading_info=det_info,
            parameter_count=sum(p.numel() for p in self.model.parameters()),
            image_processor=self.processor.image_processor.to_dict(),
            object_token_id=self.token,precision='native BF16 Ref, FP32 proposer',
            selection='native CUDA torch.topk(k=1) over sigmoid classifier scores'))

    def proposals(self,image,filename,source_path):
        key=hashlib.sha256(filename.encode()).hexdigest()
        path=self.output/'proposal_cache'/f'{key}.json'
        stat=source_path.stat()
        identity=dict(filename=filename,width=image.width,height=image.height,
                      image_size_bytes=stat.st_size,image_mtime_ns=stat.st_mtime_ns)
        if path.exists():
            saved=json.loads(path.read_text())
            if any(saved.get(k)!=v for k,v in identity.items()):
                raise ValueError(f'Proposal image changed: {filename}')
            return saved['boxes']
        with torch.inference_mode():
            result=self.detector([str(source_path)])[0]
        boxes=result['bboxes'].float().cpu().tolist()
        path.parent.mkdir(parents=True,exist_ok=True)
        atomic_json(path,dict(**identity,boxes=boxes))
        return boxes

    def __call__(self,image,filename,expression,source_path):
        from wedetect_ref.models.vision_process import process_vision_info
        boxes=self.proposals(image,filename,source_path)
        if not boxes:
            return dict(candidate_boxes=[],candidate_scores=[],selected_index=None,input_shapes={})
        messages=[{'role':'user','content':[{'type':'image','image':copy.deepcopy(image)},
            {'type':'text','text':build_prompt(expression)}]},
            {'role':'assistant','content':[{'type':'text','text':'<object>'*len(boxes)}]}]
        image_inputs,video_inputs=process_vision_info(messages,image_patch_size=16)
        inputs=self.processor(text=[self.processor.apply_chat_template(messages,tokenize=False)],
            images=image_inputs,videos=video_inputs,return_tensors='pt',padding=True,do_resize=False).to(self.device)
        proposals=[torch.tensor(boxes).to(self.device).to(self.model.dtype)]
        with torch.inference_mode():
            pred=self.model(**inputs,bboxes=copy.deepcopy(proposals),ori_shapes=[image.size],
                bboxes_id=self.token,image_inputs=image_inputs)
            scores=pred.logits.sigmoid()[inputs['input_ids']==self.token].view(-1)
            if len(scores)!=len(boxes):raise ValueError('Classifier length mismatch')
            _,idx=torch.topk(scores,1,dim=0)
        return dict(candidate_boxes=proposals[0].float().cpu().tolist(),
            candidate_scores=scores.float().cpu().tolist(),selected_index=int(idx.item()),
            input_shapes={k:list(v.shape) for k,v in inputs.items()},
            proposal_boxes_fp32=boxes)
