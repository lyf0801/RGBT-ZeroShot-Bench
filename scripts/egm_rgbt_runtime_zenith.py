"""EGM RGB-T: scoped SGLang 0.5.5 hooks; original single-modal code untouched.

One image token retains native Qwen3-VL geometry. The PNG carrier transports
unmodified RGB bytes and lossless three-channel T bytes in metadata; the native
processor runs independently for each. ALL main/DeepStack projected groups sum.
"""
from __future__ import annotations
import asyncio, base64, contextlib, ctypes, dataclasses, hashlib, io, json, os
from pathlib import Path
import signal, socket, subprocess, sys, tempfile, time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))
CARRIER_KEY = 'egm_rgbt_pair_v1'
_INSTALLED = False
_AUDIT_FEATURES = {}
_AUDIT_CONTEXT = None
_AUDIT_COUNTER = 0

def _audit_save(kind, payload):
    folder = os.environ.get('EGM_RGBT_AUDIT_DIR')
    if not folder:
        return None
    import torch
    global _AUDIT_COUNTER
    _AUDIT_COUNTER += 1
    target = Path(folder) / f'{kind}_{os.getpid()}_{_AUDIT_COUNTER:06d}.pt'
    target.parent.mkdir(parents=True, exist_ok=True)
    def cpu(v):
        if isinstance(v, torch.Tensor): return v.detach().cpu().clone()
        if isinstance(v, dict): return {k: cpu(x) for k,x in v.items()}
        if isinstance(v, (list,tuple)): return [cpu(x) for x in v]
        return v
    torch.save(cpu(payload), target)
    return str(target)

def build_carrier(rgb_path, thermal):
    import numpy as np
    from PIL import Image, PngImagePlugin
    rgb_path = Path(rgb_path)
    original = rgb_path.read_bytes()
    with Image.open(io.BytesIO(original)) as image:
        rgb = image.convert('RGB'); size = rgb.size
    thermal = np.asarray(thermal)
    if thermal.dtype != np.uint8 or thermal.shape != (size[1],size[0],3):
        raise ValueError('RGB-T requires equal-size original RGB and uint8 HWC3 T')
    if not (np.array_equal(thermal[...,0],thermal[...,1]) and np.array_equal(thermal[...,0],thermal[...,2])):
        raise ValueError('Thermal channels must be identical first-channel copies')
    stream=io.BytesIO(); Image.fromarray(thermal).save(stream,format='PNG')
    tbytes=stream.getvalue()
    pair_id=hashlib.sha256(original+b'\0EGM-RGBT\0'+tbytes).hexdigest()
    metadata=PngImagePlugin.PngInfo()
    metadata.add_text(CARRIER_KEY,json.dumps(dict(rgb=base64.b64encode(original).decode(),thermal=base64.b64encode(tbytes).decode(),pair_id=pair_id)),zip=True)
    target=io.BytesIO(); rgb.save(target,format='PNG',pnginfo=metadata)
    return 'data:image/png;base64,'+base64.b64encode(target.getvalue()).decode(), pair_id

def decode_carrier(data):
    from PIL import Image, PngImagePlugin
    # Payload is image pixels, not executable objects. Scope to our loopback server.
    PngImagePlugin.MAX_TEXT_CHUNK=max(PngImagePlugin.MAX_TEXT_CHUNK,64*1024*1024)
    PngImagePlugin.MAX_TEXT_MEMORY=max(PngImagePlugin.MAX_TEXT_MEMORY,256*1024*1024)
    if hasattr(data,'url'): data=data.url
    if not isinstance(data,str) or not data.startswith('data:image/png;base64,'):
        raise ValueError('EGM RGB-T service accepts only its paired PNG carrier')
    raw=base64.b64decode(data.split(',',1)[1],validate=True)
    with Image.open(io.BytesIO(raw)) as im:
        value=im.info.get(CARRIER_KEY)
        if value is None: raise ValueError('Missing RGB-T carrier metadata')
        payload=json.loads(value)
    rgb=base64.b64decode(payload['rgb'],validate=True)
    thermal=base64.b64decode(payload['thermal'],validate=True)
    expected=hashlib.sha256(rgb+b'\0EGM-RGBT\0'+thermal).hexdigest()
    if expected!=payload['pair_id']: raise ValueError('Carrier pair integrity mismatch')
    return rgb,thermal,expected

def install_native_hooks():
    """Process-local hooks run in each spawn child, never edit installed sources."""
    global _INSTALLED
    if _INSTALLED: return
    from importlib.metadata import version
    if version('sglang')!='0.5.5': raise RuntimeError('EGM requires existing SGLang 0.5.5')
    import numpy as np
    import torch
    # Establish the exact native launcher dependency order before model imports.
    # Direct Qwen imports hit SGLang0.5.5 linear/quantization circular imports.
    import sglang.srt.entrypoints.http_server  # noqa: F401
    from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor
    from sglang.srt.models import qwen3_vl
    original_process=QwenVLImageProcessor.process_mm_data_async
    original_feature=qwen3_vl.Qwen3VLForConditionalGeneration.get_image_feature
    original_general=qwen3_vl.general_mm_embed_routine
    original_language=qwen3_vl.Qwen3LLMModel.forward

    async def paired_process(self,image_data,input_text,request_obj,*args,**kwargs):
        if len(image_data or [])!=1: raise ValueError('One paired image per REC expression required')
        rgb,t,pair_id=decode_carrier(image_data[0])
        rgb_data='data:application/octet-stream;base64,'+base64.b64encode(rgb).decode()
        t_data='data:image/png;base64,'+base64.b64encode(t).decode()
        torch.cuda.set_device(int(os.environ.get('EGM_RGBT_GPU_ID','0')))
        first=await original_process(self,[rgb_data],input_text,request_obj,*args,**kwargs)
        second=await original_process(self,[t_data],input_text,request_obj,*args,**kwargs)
        if len(first['mm_items'])!=1 or len(second['mm_items'])!=1:
            raise ValueError('Expected one native image item per modality')
        for key in ('input_ids','im_start_id','im_end_id','im_token_id','video_token_id','audio_token_id','mrope_positions','mrope_position_delta'):
            a,b=first[key],second[key]
            if isinstance(a,torch.Tensor): equal=torch.equal(a,b)
            elif isinstance(a,np.ndarray): equal=np.array_equal(a,b)
            else: equal=a==b
            if not equal: raise ValueError('RGB/T native token/position mismatch: '+key)
        item,other=first['mm_items'][0],second['mm_items'][0]
        if os.environ.get('EGM_RGBT_AUDIT_DIR'):
            # Fresh unchanged native route, same original bytes, actual CUDA fast processor.
            controls=[]
            for data,actual in ((rgb_data,first),(t_data,second)):
                control=await original_process(self,[data],input_text,request_obj,*args,**kwargs)
                native=control['mm_items'][0];got=actual['mm_items'][0]
                if not torch.equal(native.feature,got.feature) or not torch.equal(native.image_grid_thw,got.image_grid_thw):
                    raise ValueError('Native fast processor parity failed')
                controls.append(dict(feature=native.feature,image_grid_thw=native.image_grid_thw,input_ids=control['input_ids']))
            _audit_save('native_processor_controls',dict(pair_id=pair_id,rgb=controls[0],thermal=controls[1],native_parity=True,device=torch.cuda.current_device()))
        if not torch.equal(item.image_grid_thw,other.image_grid_thw) or tuple(item.feature.shape)!=tuple(other.feature.shape):
            raise ValueError('RGB/T native patch geometry mismatch')
        item.model_specific_data['rgbt_thermal_feature']=other.feature
        item.model_specific_data['rgbt_pair_id']=pair_id
        # BOTH modalities enter native radix and multimodal cache identity.
        item.hash=int(pair_id[:16],16)
        item.pad_value=None
        _audit_save('processor',dict(pair_id=pair_id,rgb_bytes_sha256=hashlib.sha256(rgb).hexdigest(),thermal_bytes_sha256=hashlib.sha256(t).hexdigest(),rgb_feature=item.feature,thermal_feature=other.feature,image_grid_thw=item.image_grid_thw,input_ids=first['input_ids'],mrope_positions=first['mrope_positions'],mrope_position_delta=first['mrope_position_delta']))
        return first

    def paired_feature(self,items):
        if not items: raise ValueError('Empty paired visual input')
        for item in items:
            if 'rgbt_thermal_feature' not in item.model_specific_data: raise ValueError('Unpaired item reached EGM RGB-T visual encoder')
        if not getattr(self,'_rgbt_frozen',False):
            self.requires_grad_(False);self.eval();self._rgbt_frozen=True
            info=dict(parameters=sum(p.numel() for p in self.parameters()),trainable=sum(p.numel() for p in self.parameters() if p.requires_grad),dtypes=sorted({str(p.dtype) for p in self.parameters()}),deepstack_indexes=list(self.deepstack_visual_indexes),spatial_merge_size=int(self.config.vision_config.spatial_merge_size))
            _audit_save('model',info)
            print('[EGM RGB-T] frozen native model '+json.dumps(info),flush=True)
        rgb=original_feature(self,items)
        thermal_items=[dataclasses.replace(item,feature=item.rgbt_thermal_feature) for item in items]
        thermal=original_feature(self,thermal_items)
        if rgb.shape!=thermal.shape: raise ValueError('Projected visual feature shape mismatch')
        fused=rgb+thermal
        if fused.shape[-1]!=self.config.hidden_size*(1+self.num_deepstack_embeddings):
            raise ValueError('Native packed main/DeepStack width mismatch')
        if os.environ.get('EGM_RGBT_AUDIT_DIR'):
            offset=0
            merge=int(self.config.vision_config.spatial_merge_size)
            for item in items:
                n=int(torch.prod(item.image_grid_thw,dim=1).sum().item())//(merge*merge)
                record=dict(pair_id=item.rgbt_pair_id,pair_hash=item.hash,pad_value=item.pad_value,image_grid_thw=item.image_grid_thw,rgb_feature=rgb[offset:offset+n],thermal_feature=thermal[offset:offset+n],fused_feature=fused[offset:offset+n],hidden_size=int(self.config.hidden_size),num_deepstack_embeddings=int(self.num_deepstack_embeddings))
                _audit_save('fusion',record)
                _AUDIT_FEATURES[item.hash]=record
                offset+=n
            if offset!=fused.shape[0]: raise ValueError('Packed visual batch partition mismatch')
        return fused

    def audited_general(*args,**kwargs):
        global _AUDIT_CONTEXT
        active=os.environ.get('EGM_RGBT_AUDIT_DIR')
        if not active: return original_general(*args,**kwargs)
        if args: raise ValueError('Expected native keyword general_mm_embed_routine call')
        batch=kwargs['forward_batch']
        if torch.cuda.is_current_stream_capturing() or batch.forward_mode.is_decode() or not batch.contains_mm_inputs():
            return original_general(**kwargs)
        old=_AUDIT_CONTEXT
        items=[item for mm in batch.mm_inputs if mm is not None for item in mm.mm_items if item is not None]
        _AUDIT_CONTEXT=dict(input_ids=kwargs['input_ids'].detach().clone(),items=items)
        try: return original_general(**kwargs)
        finally: _AUDIT_CONTEXT=old

    def audited_language(self,*args,**kwargs):
        context=_AUDIT_CONTEXT
        if context is not None and not torch.cuda.is_current_stream_capturing():
            embeds=kwargs.get('input_embeds');deep=kwargs.get('input_deepstack_embeds')
            if embeds is None or deep is None: raise ValueError('Missing actual main/DeepStack language consumer inputs')
            ids=context['input_ids']; mask=torch.zeros_like(ids,dtype=torch.bool)
            expected_main=embeds.detach().clone();expected_deep=torch.zeros_like(deep)
            item_records=[];seen_pairs=set()
            for item in context['items']:
                if item.hash in seen_pairs: continue
                seen_pairs.add(item.hash)
                selected=ids==item.pad_value
                if not selected.any(): continue
                cached=_AUDIT_FEATURES.get(item.hash)
                if cached is None: raise ValueError('Audit cache missing native fused visual input')
                features=cached['fused_feature'].to(embeds.device,embeds.dtype)
                selected_n=int(selected.sum())
                if selected_n%features.shape[0]: raise ValueError('Native visual consumer length mismatch')
                features=features.repeat(selected_n//features.shape[0],1)
                h=embeds.shape[-1];expected_main[selected]=features[:,:h];expected_deep[selected]=features[:,h:];mask|=selected
                item_records.append(dict(pair_id=item.rgbt_pair_id,pair_hash=item.hash,rows=torch.where(selected)[0]))
            native_text=self.embed_tokens(ids.clamp(0,self.embed_tokens.num_embeddings-1))
            main_ok=torch.equal(embeds[mask],expected_main[mask]); deep_ok=torch.equal(deep,expected_deep);text_ok=torch.equal(embeds[~mask],native_text[~mask])
            if not(main_ok and deep_ok and text_ok): raise ValueError('Actual native main/deepstack/nonimage consumer mismatch')
            _audit_save('consumer',dict(input_ids=ids,image_mask=mask,items=item_records,actual_input_embeds=embeds,actual_deepstack_embeds=deep,native_text_embeddings=native_text,expected_input_embeds=expected_main,expected_deepstack_embeds=expected_deep,main_equal=main_ok,deepstack_equal=deep_ok,nonimage_equal=text_ok))
        return original_language(self,*args,**kwargs)

    QwenVLImageProcessor.process_mm_data_async=paired_process
    qwen3_vl.Qwen3VLForConditionalGeneration.get_image_feature=paired_feature
    qwen3_vl.general_mm_embed_routine=audited_general
    qwen3_vl.Qwen3LLMModel.forward=audited_language
    _INSTALLED=True


class Runtime:
    """One owned native server, unchanged async OpenAI requests in ordered waves."""
    def __init__(self,checkpoint,device,root=ROOT,output=None,seed=42,timeout=900):
        self.checkpoint=Path(checkpoint).resolve();self.root=Path(root).resolve();self.output=Path(output) if output else self.root/'runs/task_tmp/egm_rgbt'
        self.device=str(device);self.seed=int(seed);self.timeout=float(timeout);self.process=None;self.client=None;self.loading={};self.last_fusion_audit=None
        if self.seed!=42: raise ValueError('Preserve native EGM seed42')
    async def __aenter__(self):
        import httpx
        from openai import AsyncOpenAI
        from importlib.metadata import version
        if version('sglang')!='0.5.5': raise RuntimeError('Existing EGM SGLang0.5.5 required')
        gpu=int(self.device.split(':')[-1]) if ':' in self.device else 0
        self.output.mkdir(parents=True,exist_ok=True)
        short_root=self.root.parents[1]/'.tmp';short_root.mkdir(parents=True,exist_ok=True)
        self.short_tmp=tempfile.TemporaryDirectory(prefix='egmr_',dir=str(short_root))
        with socket.socket() as sock: sock.bind(('127.0.0.1',0));self.port=sock.getsockname()[1]
        environment=os.environ.copy()
        # Native services each form their own TP/DP=1 process tree, not outer DDP.
        for key in list(environment):
            if key.startswith('TORCHELASTIC_') or key in (
                'RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE',
                'GROUP_RANK','GROUP_WORLD_SIZE','ROLE_RANK','ROLE_WORLD_SIZE',
                'ROLE_NAME','MASTER_ADDR','MASTER_PORT',
            ):
                environment.pop(key,None)
        environment.update(EGM_RGBT_SERVICE='1',EGM_RGBT_GPU_ID=str(gpu),TMPDIR=self.short_tmp.name,TMP=self.short_tmp.name,TEMP=self.short_tmp.name,PYTHONNOUSERSITE='1')
        environment['PYTHONPATH']=str(self.root/'scripts')+os.pathsep+str(self.root)
        command=[sys.executable,'-u',str(Path(__file__).resolve()),'--serve','--model-path',str(self.checkpoint),'--served-model-name','egm8b','--chat-template',str(self.checkpoint/'chat_template.jinja'),'--host','127.0.0.1','--port',str(self.port),'--nnodes','1','--node-rank','0','--dp-size','1','--tp-size','1','--dtype','auto','--mem-fraction-static','0.8','--random-seed','42','--base-gpu-id',str(gpu)]
        # The client submits at most 16 requests per wave. Keep native CUDA
        # graphs, but do not warm up unused batch sizes up to the A100 default
        # of 256.
        command += ['--cuda-graph-max-bs','16']
        self.service_log=(self.output/'service.log').open('ab',buffering=0)
        parent=os.getpid()
        def parent_death():
            ctypes.CDLL(None).prctl(1,signal.SIGTERM)
            if os.getppid()!=parent: os.kill(os.getpid(),signal.SIGTERM)
        self.process=subprocess.Popen(command,cwd=self.root/'vendor/EGM',env=environment,stdout=self.service_log,stderr=subprocess.STDOUT,start_new_session=True,preexec_fn=parent_death)
        self.loading=dict(engine='SGLang',version=version('sglang'),dtype='auto; native expected FP16',seed=42,dp_size=1,tp_size=1,mem_fraction_static=.8,cuda_graph_max_bs=16,base_gpu_id=gpu,service_pid=self.process.pid,command=command,service_log=str(self.output/'service.log'),fusion='full packed main+3DeepStack raw sum',port=self.port)
        try:
            async with httpx.AsyncClient(trust_env=False,timeout=3) as http:
                start=time.monotonic()
                while True:
                    if self.process.poll() is not None:
                        log_path=self.output/'service.log'
                        with log_path.open('rb') as log:
                            log.seek(0,2);log.seek(max(0,log.tell()-12000))
                            tail=log.read().decode('utf8',errors='replace').replace('\r','\n')
                        raise RuntimeError(f'Native EGM RGB-T server exited {self.process.returncode}; inspect {log_path}\nNative service log tail:\n{tail}')
                    try:
                        response=await http.get(f'http://127.0.0.1:{self.port}/health')
                        if response.status_code==200: break
                    except httpx.HTTPError: pass
                    if time.monotonic()-start>max(self.timeout,1200): raise TimeoutError('EGM native service readiness timed out')
                    await asyncio.sleep(2)
                info=await http.get(f'http://127.0.0.1:{self.port}/get_server_info');info.raise_for_status()
                self.loading['server_info']=info.json()
                (self.output/'server_info.json').write_text(json.dumps(info.json(),indent=2))
            transport=httpx.AsyncClient(trust_env=False,timeout=self.timeout,limits=httpx.Limits(max_connections=18,max_keepalive_connections=16))
            self.client=AsyncOpenAI(base_url=f'http://127.0.0.1:{self.port}/v1',api_key='none',http_client=transport,timeout=self.timeout,max_retries=0)
            return self
        except BaseException:
            await self.__aexit__(*sys.exc_info());raise
    async def infer_many(self,pairs,max_tokens=4096):
        from egm_protocol import PROMPT_TEMPLATE,SAMPLING,parse_box
        if self.client is None: raise RuntimeError('Enter Runtime before inference')
        if not(0<len(pairs)<=16) or max_tokens!=4096: raise ValueError('Native EGM uses waves <=16 and4096 max tokens')
        async def infer(rgb,t,phrase):
            image_url,pair_id=build_carrier(rgb,t)
            started=time.perf_counter()
            response=await self.client.chat.completions.create(model='egm8b',messages=[dict(role='user',content=[dict(type='image_url',image_url=dict(url=image_url,detail='high')),dict(type='text',text=PROMPT_TEMPLATE.format(sent=phrase))])],max_tokens=max_tokens,**{k:v for k,v in SAMPLING.items() if k not in('top_k','repetition_penalty')},extra_body={k:SAMPLING[k] for k in('top_k','repetition_penalty')})
            choice=response.choices[0];raw=choice.message.content;box,route=parse_box(raw)
            return dict(normalized_box=box,raw_answer=raw,parse_route=route,reasoning_content=getattr(choice.message,'reasoning_content',None),finish_reason=choice.finish_reason,usage=response.usage.model_dump() if response.usage else None,latency_s=time.perf_counter()-started,fusion_audit=dict(pair_id=pair_id,visual_groups='main + all three DeepStack',operation='raw addition before native consumers'))
        values=await asyncio.gather(*(infer(*pair) for pair in pairs))
        if values: self.last_fusion_audit=values[0]['fusion_audit']
        return values
    async def __aexit__(self,*exc):
        if self.client is not None:
            await self.client.close();self.client=None
        if self.process is not None:
            with contextlib.suppress(ProcessLookupError): os.killpg(self.process.pid,signal.SIGTERM)
            for _ in range(100):
                if self.process.poll() is not None: break
                await asyncio.sleep(.1)
            with contextlib.suppress(ProcessLookupError): os.killpg(self.process.pid,signal.SIGKILL)
            with contextlib.suppress(Exception): await asyncio.to_thread(self.process.wait,timeout=10)
            self.process=None
        if getattr(self,'service_log',None): self.service_log.close()
        if getattr(self,'short_tmp',None): self.short_tmp.cleanup()

# multiprocessing spawn reexecutes this file as __mp_main__. Install there too.
if os.environ.get('EGM_RGBT_SERVICE')=='1':
    install_native_hooks()

if __name__=='__main__':
    if '--serve' not in sys.argv: raise SystemExit('Use the EGM RGB-T evaluator')
    sys.argv.remove('--serve')
    from sglang.srt.server_args import prepare_server_args
    from sglang.launch_server import run_server
    from sglang.srt.utils import kill_process_tree
    try: run_server(prepare_server_args(sys.argv[1:]))
    finally: kill_process_tree(os.getpid(),include_parent=False)
