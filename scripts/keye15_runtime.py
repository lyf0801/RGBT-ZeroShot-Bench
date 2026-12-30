"""Keye-VL-1.5 single-image model and coordinate decoding."""
from rec_prompts_and_boxes import keye_boxes, task_prompt


def check_loading(info):
    bad={k:info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs') if info.get(k)}
    if bad:raise RuntimeError('Checkpoint loading mismatch: '+str(bad))
    return {k:sorted(v) if isinstance(v,set) else v for k,v in info.items()}

def tensors(inputs,torch):
    return {k:list(v.shape) for k,v in inputs.items() if torch.is_tensor(v)}

class KeyeRuntime:
    def __init__(self,checkpoint,device):
        import torch
        from transformers import AutoModel,AutoProcessor
        self.torch=torch;self.device=torch.device(device);torch.cuda.set_device(self.device)
        model,info=AutoModel.from_pretrained(str(checkpoint),trust_remote_code=True,local_files_only=True,
            torch_dtype='auto',device_map={'':str(self.device)},output_loading_info=True,attn_implementation='flash_attention_2')
        self.model=model.eval().requires_grad_(False)
        self.processor=AutoProcessor.from_pretrained(str(checkpoint),trust_remote_code=True,local_files_only=True)
        self.loading=dict(loading_info=check_loading(info),image_processor=self.processor.image_processor.to_dict(),generation_config=model.generation_config.to_dict())
    def __call__(self,path,expression,seed):
        from PIL import Image
        from keye_vl_utils import process_vision_info
        torch=self.torch;torch.manual_seed(seed);torch.cuda.manual_seed(seed)
        with Image.open(path) as im:w,h=im.size
        query=task_prompt(expression)
        # Author-documented mode-control token, separated from the common task.
        sent=query+' /no_think'
        messages=[{'role':'user','content':[{'type':'image','image':str(path)},{'type':'text','text':sent}]}]
        prompt=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        images,videos,extra=process_vision_info(messages)
        inputs=self.processor(text=[prompt],images=images,videos=videos,padding=True,return_tensors='pt',**extra).to(self.device)
        with torch.inference_mode():ids=self.model.generate(**inputs,max_new_tokens=1024)
        ids=ids[:,inputs.input_ids.shape[1]:]
        raw=self.processor.batch_decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)[0]
        response=self.processor.batch_decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
        return dict(**keye_boxes(raw,w,h),query=query,sent_text=sent,mode_control_token='/no_think',rendered_chat_prompt=prompt,response=response,response_with_special_tokens=raw,original_size=[w,h],processor_tensor_shapes=tensors(inputs,torch),output_tokens=int(ids.shape[1]))
