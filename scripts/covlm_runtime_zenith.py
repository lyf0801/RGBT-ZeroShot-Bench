"""CoVLM official RefCOCO non-legacy inference; no target annotations enter runtime."""
import math
import time
from unittest.mock import patch
import numpy as np
import torch
from PIL import Image
from transformers import AutoConfig
from open_flamingo.src import factory
import open_clip

class Runtime:
    def __init__(self, model_path, device, root):
        torch.cuda.set_device(device)
        self.device=device
        config_path=root/'checkpoints/covlm-pythia-2.8b-config'
        # The official checkpoint contains the complete model (including CLIP).
        # Build the same architecture without downloading redundant initial weights;
        # strict=True below must overwrite every state key before any inference.
        original_clip=open_clip.create_model_and_transforms
        def clip_from_config(name, pretrained=None, **kwargs):
            return original_clip(name,pretrained=None,**kwargs)
        def language_from_config(path, **kwargs):
            return factory.AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(str(config_path),local_files_only=True))
        with patch.object(open_clip,'create_model_and_transforms',side_effect=clip_from_config), patch.object(factory.AutoModelForCausalLM,'from_pretrained',side_effect=language_from_config):
            model,self.processor,self.tokenizer,self.visual_tokens=factory.create_model_and_transforms(
                'ViT-L-14','datacomp_xl_s13b_b90k',str(config_path),str(config_path),use_local_files=True)
        checkpoint=torch.load(model_path/'checkpoint_15000.pt',map_location='cpu',weights_only=False)
        state={k.replace('module.',''):v for k,v in checkpoint['model_state_dict'].items()}
        removed=[]
        if 'vision_encoder.logit_scale' in state:
            for k in ('vision_encoder.logit_scale','vision_encoder.visual.proj','vision_encoder.visual.ln_post.weight','vision_encoder.visual.ln_post.bias'):
                del state[k];removed.append(k)
        info=model.load_state_dict(state,strict=True)
        self.loading=dict(missing_keys=info.missing_keys,unexpected_keys=info.unexpected_keys,
            removed_obsolete_keys_per_official_eval=removed,state_keys=len(state),parameters=sum(p.numel() for p in model.parameters()),
            dtype=str(next(model.parameters()).dtype),transformers_source='official CoVLM fork 4.34.0.dev0',
            initialization='config only; all parameters/buffers strictly overwritten by complete official checkpoint',
            precision='FP32 model with official FP16 autocast')
        del checkpoint,state
        self.model=model.to(device).eval()
        self.media_id=self.tokenizer('<|#image#|>',add_special_tokens=False)['input_ids'][-1]
        self.object_id=self.tokenizer('<|#object#|>',add_special_tokens=False)['input_ids'][-1]
        self.size=self.processor.transforms[0].size
        if isinstance(self.size,(tuple,list)):
            assert len(set(self.size))==1
            self.size=self.size[0]
        assert self.size==224 and self.visual_tokens==256,(self.size,self.visual_tokens)

    def _encode(self,prompt):
        encoding=self.tokenizer([prompt],padding='longest',truncation=True,return_tensors='pt',max_length=2000)
        ids=encoding['input_ids'].to(self.device)
        positions=((ids==self.media_id).nonzero(as_tuple=True)[-1]+1).tolist()
        return dict(lang_x=ids,attention_mask=encoding['attention_mask'].to(self.device),image_nums=[1],image_start_index_list=[[x] for x in positions])

    def __call__(self,image_path,phrase):
        with Image.open(image_path) as im:image=im.convert('RGB')
        w,h=image.size
        # Official refcoco.py explicitly stretches to the native 224 square before
        # its OpenCLIP processor. This is official preprocessing, not GroundBench.
        image=image.resize((self.size,self.size))
        pixels=self.processor(image).unsqueeze(0).unsqueeze(1).unsqueeze(0).to(self.device)
        text=phrase.rstrip('.').strip().replace('"','').capitalize()
        prefix=f'{self.tokenizer.bos_token}<|#image#|>{self.tokenizer.pad_token*self.visual_tokens}<|#endofimage#|>'
        prompt=f'{prefix}<|#object#|>{text}<|#endofobject#|><|#visual#|>'
        torch.cuda.synchronize(self.device);started=time.perf_counter()
        with torch.inference_mode(),torch.cuda.amp.autocast(dtype=torch.float16):
            outputs=self.model(vision_x=pixels,labels=None,**self._encode(prompt))
        boxes=np.asarray(outputs['boxes']);scores=np.asarray(outputs['scores'])
        del outputs
        native_boxes=boxes.tolist();native_scores=scores.tolist()
        candidates=[[float(b[0])*w/224,float(b[1])*h/224,float(b[2])*w/224,float(b[3])*h/224] for b in boxes]
        losses=[];kept=[];chosen=None;error=None;rerank_prompt=None
        if len(scores):
            kept=np.flatnonzero(scores>=scores[0]*0.5).tolist()
            text=text.lower().strip()
            if text.split(' ')[0] not in ['a','an','the','one','two','three','four','five','six','seven','eight','nine','ten','several','some']:
                text='a '+text
            rerank_prompt=f'{prefix}There is<|#object#|><|#previsual#|><|#prebox#|><|#object#|> {text}'
            for i in kept:
                enc=self._encode(rerank_prompt)
                added=[torch.tensor(boxes[i]/224).to(self.device).unsqueeze(0).clamp(0,0.99)]
                labels=enc['lang_x'].clone()
                start_idx=(enc['lang_x']==self.object_id).nonzero()[-1,-1]
                labels[0,:start_idx+1]=-100
                with torch.inference_mode(),torch.cuda.amp.autocast(dtype=torch.float16):
                    output=self.model(vision_x=pixels,labels=labels,added_bbox_list=added,**enc)
                loss=output.loss.detach().cpu()
                losses.append((loss.sum()/(loss!=0).sum()).item())
                del output
            if losses and all(math.isfinite(v) for v in losses):chosen=kept[int(np.argmin(losses))]
            else:error='Nonfinite/empty official candidate language losses'
        else:error='No candidate from official detector/NMS'
        pred=candidates[chosen] if chosen is not None else None
        if pred is not None and (not all(math.isfinite(v) for v in pred) or pred[2]<=pred[0] or pred[3]<=pred[1]):
            pred=None;error='Nonfinite or degenerate selected native box'
        torch.cuda.synchronize(self.device)
        return dict(pred_xyxy=pred,parse_error=error,candidate_boxes=candidates,candidate_scores=native_scores,
            response=dict(native_boxes_xyxy_224=native_boxes,native_scores=native_scores,retained_indices=kept,
                          candidate_language_losses=losses,selected_index=chosen),
            prompt=prompt,rerank_prompt=rerank_prompt,processed_expression=text,
            encoder_input_shape=list(pixels.shape),inference_seconds=time.perf_counter()-started)
