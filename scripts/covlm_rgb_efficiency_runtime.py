"""Efficiency-only decoded RGB delivery; native CoVLM inference body is unchanged."""
import ast
import inspect
import math
import textwrap
import time
import numpy as np
import torch
from PIL import Image
from covlm_runtime_zenith import Runtime as AcceptedRuntime


class Runtime(AcceptedRuntime):
    def __call__(self, image, phrase):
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


def assert_native_parity():
    original = ast.parse(textwrap.dedent(inspect.getsource(AcceptedRuntime.__call__))).body[0]
    adapted = ast.parse(textwrap.dedent(inspect.getsource(Runtime.__call__))).body[0]
    expected = ast.parse("with Image.open(image_path) as im:image=im.convert('RGB')").body[0]
    if ast.dump(original.body[0], include_attributes=False) != ast.dump(expected, include_attributes=False):
        raise ValueError('Accepted CoVLM image delivery changed; audit before timing')
    original.body = original.body[1:]
    original.args.args[1].arg = 'image'
    if ast.dump(original, include_attributes=False) != ast.dump(adapted, include_attributes=False):
        raise ValueError('CoVLM efficiency inference differs from accepted native RGB AST')
    if Runtime.__init__ is not AcceptedRuntime.__init__ or Runtime._encode is not AcceptedRuntime._encode:
        raise ValueError('Original constructor and native tokenization must be reused')
    return dict(inference_ast_equal_after_image_delivery=True,
                native_constructor_and_encode_reused=True,
                inference_change='only disk decode delivery moved outside the request timer')


def image_tensor_parity(runtime, path, decoded):
    with Image.open(path) as source:
        original = source.convert('RGB')
    if original.size != decoded.size or original.tobytes() != decoded.tobytes():
        raise ValueError('Native and predecoded RGB pixels differ')
    a = runtime.processor(original.resize((runtime.size, runtime.size)))
    b = runtime.processor(decoded.resize((runtime.size, runtime.size)))
    if a.dtype != b.dtype or not torch.equal(a, b):
        raise ValueError('CoVLM native preprocessor tensors differ')
    return dict(original_size=list(original.size), native_processor_tensor_equal=True,
                dtype=str(a.dtype), encoder_input_shape=[1,1,1]+list(a.shape))
