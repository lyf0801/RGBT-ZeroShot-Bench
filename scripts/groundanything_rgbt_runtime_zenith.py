"""GroundAnything RGB-T: process-local hooks around unchanged bundled DLM service."""
import base64,contextlib,ctypes,dataclasses,functools,hashlib,io,json,os,signal,socket,subprocess,sys,tempfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
GA=ROOT/'vendor/GroundAnything'
BUNDLE=GA/'weights/dlm_bundle_custom'
CARRIER_KEY='groundanything_rgbt_pair_v1'
_INSTALLED=False
_FEATURES={}
_CONTEXT=None
_CURRENT=None
_DENOISE_SEEN=set()

def audit(kind,**data):
    folder=os.environ.get('GROUNDANYTHING_RGBT_AUDIT_DIR')
    if folder:
        p=Path(folder)/f'service_{os.getpid()}.jsonl';p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('a') as f:f.write(json.dumps(dict(kind=kind,**data),allow_nan=False)+'\n')

def build_carrier(rgb_path,thermal):
    import numpy as np
    from PIL import Image,PngImagePlugin
    original=Path(rgb_path).read_bytes()
    with Image.open(io.BytesIO(original)) as im:rgb=im.convert('RGB');w,h=rgb.size
    if thermal.dtype!=np.uint8 or thermal.shape!=(h,w,3):raise ValueError('Original RGB/T geometry or uint8 channel contract mismatch')
    if not(np.array_equal(thermal[:,:,0],thermal[:,:,1]) and np.array_equal(thermal[:,:,0],thermal[:,:,2])):raise ValueError('T must repeat stored first channel')
    stream=io.BytesIO();Image.fromarray(thermal).save(stream,format='PNG');t=stream.getvalue()
    pair_id=hashlib.sha256(original+b'\0GROUNDANYTHING-RGBT\0'+t).hexdigest()
    meta=PngImagePlugin.PngInfo();meta.add_text(CARRIER_KEY,json.dumps(dict(rgb=base64.b64encode(original).decode(),thermal=base64.b64encode(t).decode(),pair_id=pair_id)),zip=True)
    out=io.BytesIO();rgb.save(out,format='PNG',pnginfo=meta)
    return 'data:image/png;base64,'+base64.b64encode(out.getvalue()).decode(),pair_id

def decode_carrier(data):
    import numpy as np
    from PIL import Image,PngImagePlugin
    PngImagePlugin.MAX_TEXT_CHUNK=max(PngImagePlugin.MAX_TEXT_CHUNK,64*1024**2)
    PngImagePlugin.MAX_TEXT_MEMORY=max(PngImagePlugin.MAX_TEXT_MEMORY,256*1024**2)
    if hasattr(data,'url'):data=data.url
    if not isinstance(data,str) or not data.startswith('data:image/png;base64,'):raise ValueError('Only paired PNG transport accepted')
    with Image.open(io.BytesIO(base64.b64decode(data.split(',',1)[1],validate=True))) as im:
        payload=im.info.get(CARRIER_KEY)
        if payload is None:raise ValueError('Missing RGB-T pair transport metadata')
        value=json.loads(payload);carrier=np.asarray(im.convert('RGB'))
    rgb=base64.b64decode(value['rgb'],validate=True);t=base64.b64decode(value['thermal'],validate=True)
    expected=hashlib.sha256(rgb+b'\0GROUNDANYTHING-RGBT\0'+t).hexdigest()
    if expected!=value['pair_id']:raise ValueError('Pair transport integrity mismatch')
    with Image.open(io.BytesIO(rgb)) as im:a=np.asarray(im.convert('RGB'))
    with Image.open(io.BytesIO(t)) as im:b=np.asarray(im.convert('RGB'))
    if not np.array_equal(carrier,a) or a.shape!=b.shape or not(np.array_equal(b[:,:,0],b[:,:,1]) and np.array_equal(b[:,:,0],b[:,:,2])):raise ValueError('Paired transport decoded geometry/channel/pixel mismatch')
    return rgb,t,expected

def install_native_hooks():
    global _INSTALLED
    if _INSTALLED:return
    import torch,numpy as np
    import sglang.srt.entrypoints.http_server
    from sglang_gam import gam_qwen3 as module
    from sglang_gam.qwen3_processor import GAMQwen3ImageProcessor as Processor
    Model=module.FastDVLMForConditionalGeneration
    native_process=Processor.process_mm_data_async
    native_feature=Model.get_image_feature
    native_general=module.general_mm_embed_routine
    native_language=module.Qwen3Model.forward
    native_forward=Model.forward
    native_load=Model.load_weights
    def loaded(self,*a,**kw):
        result=native_load(self,*a,**kw)  # retain native complete-core missing-weight validation
        self.requires_grad_(False);self.eval()
        audit('model',parameters=sum(p.numel() for p in self.parameters()),trainable=sum(p.numel() for p in self.parameters() if p.requires_grad),dtypes=sorted({str(p.dtype) for p in self.parameters()}),native_core_loading_check_completed=True)
        return result
    async def process(self,image_data,input_text,request_obj,*a,**kw):
        if len(image_data or [])!=1:raise ValueError('One pair/one native image placeholder per REC request required')
        try:rgb,t,pair_id=decode_carrier(image_data[0])
        except ValueError:
            if os.environ.get('GROUNDANYTHING_RGBT_VALIDATE_NATIVE')=='1':return await native_process(self,image_data,input_text,request_obj,*a,**kw)
            raise
        encoded=lambda raw:'data:application/octet-stream;base64,'+base64.b64encode(raw).decode()
        first=await native_process(self,[encoded(rgb)],input_text,request_obj,*a,**kw)
        second=await native_process(self,[encoded(t)],input_text,request_obj,*a,**kw)
        if len(first['mm_items'])!=1 or len(second['mm_items'])!=1:raise ValueError('Expected one native image per branch')
        for key in ['input_ids','im_start_id','im_end_id','im_token_id','video_token_id','mrope_positions','mrope_position_delta']:
            x,y=first[key],second[key]
            equal=torch.equal(x,y) if isinstance(x,torch.Tensor) else np.array_equal(x,y) if isinstance(x,np.ndarray) else x==y
            if not equal:raise ValueError('Native RGB/T grid/token positions differ: '+key)
        item,other=first['mm_items'][0],second['mm_items'][0]
        if not torch.equal(item.image_grid_thw,other.image_grid_thw) or item.feature.shape!=other.feature.shape:raise ValueError('Native RGB/T patch geometry differs')
        if os.environ.get('GROUNDANYTHING_RGBT_AUDIT_DIR'):
            for data,expected in [(rgb,item),(t,other)]:
                control=await native_process(self,[encoded(data)],input_text,request_obj,*a,**kw)
                got=control['mm_items'][0]
                if not(torch.equal(got.feature,expected.feature) and torch.equal(got.image_grid_thw,expected.image_grid_thw)):raise ValueError('Independent native processor mismatch')
        item.model_specific_data['rgbt_thermal_feature']=other.feature
        item.model_specific_data['rgbt_pair_id']=pair_id
        item.hash=int(pair_id[:16],16);item.pad_value=None
        audit('processor',pair_id=pair_id,rgb_bytes_sha256=hashlib.sha256(rgb).hexdigest(),thermal_bytes_sha256=hashlib.sha256(t).hexdigest(),grid=item.image_grid_thw.tolist(),pixel_shape=list(item.feature.shape),tokens=len(first['input_ids']),native_positions_equal=True,independent_native_processor=os.environ.get('GROUNDANYTHING_RGBT_AUDIT_DIR') is not None)
        return first
    def feature(self,items):
        if _CONTEXT is None:raise ValueError('Vision encoding must occur only in native multimodal prefill')
        if len(items)!=1:raise ValueError('Native max-running-requests1 / one image required')
        item=items[0];paired='rgbt_thermal_feature' in item.model_specific_data
        if not paired:
            if os.environ.get('GROUNDANYTHING_RGBT_VALIDATE_NATIVE')!='1':raise ValueError('Unpaired visual item')
            result=native_feature(self,items)
            _FEATURES[item.hash]=dict(features=result,pair_id='native_'+str(item.hash),paired=False)
            return result
        if self.use_data_parallel:raise ValueError('Only native TP1, DP1 visual route permitted')
        rgb=native_feature(self,items)
        thermal_pixels=item.rgbt_thermal_feature.to(device=item.feature.device)
        thermal=native_feature(self,[dataclasses.replace(item,feature=thermal_pixels)])
        if rgb.shape!=thermal.shape or rgb.dtype!=thermal.dtype or not torch.isfinite(rgb).all() or not torch.isfinite(thermal).all():raise ValueError('Native projected RGB/T features incompatible')
        fused=rgb+thermal
        if not torch.isfinite(fused).all():raise ValueError('Nonfinite raw visual sum')
        if os.environ.get('GROUNDANYTHING_RGBT_AUDIT_DIR'):
            grid=item.image_grid_thw
            a=self.visual(item.feature,grid);b=self.visual(thermal_pixels,grid)
            if not(torch.equal(a,rgb) and torch.equal(b,thermal) and torch.equal(a+b,fused)):raise ValueError('Independent native MoonViT+projector comparison failed')
        _FEATURES[item.hash]=dict(features=fused,pair_id=item.rgbt_pair_id,paired=True)
        audit('fusion',pair_id=item.rgbt_pair_id,shape=list(fused.shape),dtype=str(fused.dtype),operation='A+B',rgb_encoder_calls=1,thermal_encoder_calls=1,raw_sum_exact=True,independent_native_features=bool(os.environ.get('GROUNDANYTHING_RGBT_AUDIT_DIR')))
        return fused
    def general(*args,**kwargs):
        global _CONTEXT
        if args:raise ValueError('Native general embedding keyword contract changed')
        batch=kwargs['forward_batch']
        if batch.contains_mm_inputs() and not batch.forward_mode.is_decode():
            if _CONTEXT is not None:raise ValueError('Unexpected concurrent prefill')
            items=[item for mm in batch.mm_inputs if mm is not None for item in mm.mm_items if item is not None]
            _CONTEXT=dict(ids=kwargs['input_ids'].clone(),items=items)
            try:return native_general(**kwargs)
            finally:_CONTEXT=None
        return native_general(**kwargs)
    def language(self,*args,**kwargs):
        global _CURRENT
        if _CONTEXT is not None:
            ids=_CONTEXT['ids'];embeds=kwargs.get('input_embeds')
            if embeds is None:raise ValueError('Native language image scatter missing')
            mask=torch.zeros_like(ids,dtype=torch.bool);pairs=[]
            for item in _CONTEXT['items']:
                selected=ids==item.pad_value
                if not selected.any():continue
                cached=_FEATURES.pop(item.hash,None)
                cache_hit=cached is None
                if cached is None:
                    from sglang.srt.managers.mm_utils import embedding_cache
                    cached_value=embedding_cache.get([item.hash])
                    if cached_value is None:raise ValueError('Missing native fused/cache prefill feature')
                    paired='rgbt_pair_id' in item.model_specific_data
                    if not paired and os.environ.get('GROUNDANYTHING_RGBT_VALIDATE_NATIVE')!='1':raise ValueError('Unpaired cached item')
                    cached=dict(features=cached_value,pair_id=item.rgbt_pair_id if paired else 'native_'+str(item.hash),paired=paired)
                    audit('cache_hit',pair_id=cached['pair_id'],native_mm_cache_reused=True)
                expected=cached['features'].to(embeds.device,embeds.dtype)
                if int(selected.sum())!=len(expected) or not torch.equal(embeds[selected],expected):raise ValueError('Actual language image slots do not equal raw fused features')
                mask|=selected;pairs.append(cached['pair_id']);_CURRENT=cached['pair_id']
            native_text=self.get_input_embeddings()(ids.clamp(0,self.get_input_embeddings().num_embeddings-1))
            if not mask.any() or not torch.equal(embeds[~mask],native_text[~mask]):raise ValueError('Native nonimage text/position token embeddings changed')
            audit('consumer',pair_ids=pairs,visual_slots=int(mask.sum()),sequence_length=len(ids),actual_visual_slots_exact=True,nonimage_slots_native=True,native_1d_positions=True)
        return native_language(self,*args,**kwargs)
    def forward(self,input_ids,positions,forward_batch,*args,**kwargs):
        if forward_batch.forward_mode.is_dllm_extend():
            if _CONTEXT is not None:raise ValueError('Denoising reentered visual encoding')
            if _CURRENT not in _DENOISE_SEEN:
                _DENOISE_SEEN.add(_CURRENT);audit('denoise',pair_id=_CURRENT,original_dllm_branch=True,visual_reencoding=False)
        return native_forward(self,input_ids,positions,forward_batch,*args,**kwargs)
    forward=functools.wraps(native_forward)(forward)
    language=functools.wraps(native_language)(language)
    Processor.process_mm_data_async=process;Model.get_image_feature=feature
    module.general_mm_embed_routine=general;module.Qwen3Model.forward=language
    Model.forward=forward;Model.load_weights=loaded
    _INSTALLED=True

class Runtime:
    def __init__(self,output,timeout=1200):
        self.output=Path(output);self.timeout=timeout;self.process=None;self.log=None
    def __enter__(self):
        sys.path[:0]=[str(GA),str(ROOT/'scripts')]
        from transformers import AutoTokenizer
        from safetensors import safe_open
        from infer.serve_sglang import build_launch
        from models.dependency_contract import verify_dependency
        revision=verify_dependency('sglang')
        tokenizer=AutoTokenizer.from_pretrained(BUNDLE,trust_remote_code=True,local_files_only=True)
        mask=tokenizer.encode('|<MASK>|',add_special_tokens=False)
        with safe_open(BUNDLE/'model.safetensors',framework='pt') as weights:vocab=weights.get_slice('base_model.model.language_model.embed_tokens.weight').get_shape()[0]
        if len(mask)!=1 or mask[0]!=vocab-1 or len(tokenizer)!=vocab:raise ValueError('Native DLM bundle/mask mismatch')
        self.output.mkdir(parents=True,exist_ok=True)
        with socket.socket() as s:s.bind(('127.0.0.1',0));self.port=s.getsockname()[1]
        paths=[str(GA/'vendor/sglang'),str(GA/'infer/engines'),str(GA),str(ROOT/'scripts'),str(ROOT)]
        command,env,settings,yaml_path=build_launch(BUNDLE,self.output,'denoise',mask[0],vocab,tokenizer.convert_tokens_to_ids('<|im_end|>'),paths,os.environ,'127.0.0.1',self.port,'groundinganything')
        import yaml
        yaml_path.write_text(yaml.safe_dump(settings['algorithm_config']))
        command=[sys.executable,'-u',str(Path(__file__).resolve()),'--serve',*command[3:]]
        env['GROUNDANYTHING_RGBT_SERVICE']='1'
        for key in ['RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','MASTER_ADDR','MASTER_PORT']:env.pop(key,None)
        self.loading=dict(command=command,engine='native bundled SGLang DLM',revision=revision,decoder=settings,precision='BF16',tp=1,dp=1,actual_gpu_count=1,cuda_graph_disabled=True)
        self.log=(self.output/'service.log').open('ab',buffering=0)
        tmp_root=ROOT.parents[1]/'.tmp';tmp_root.mkdir(exist_ok=True);self.temp=tempfile.TemporaryDirectory(prefix='gar_',dir=tmp_root)
        env.update(TMPDIR=self.temp.name,TMP=self.temp.name,TEMP=self.temp.name)
        parent=os.getpid()
        def death():
            ctypes.CDLL(None).prctl(1,signal.SIGTERM)
            if os.getppid()!=parent:os.kill(os.getpid(),signal.SIGTERM)
        self.process=subprocess.Popen(command,cwd=GA,env=env,stdout=self.log,stderr=subprocess.STDOUT,start_new_session=True,preexec_fn=death)
        self.base_url=f'http://127.0.0.1:{self.port}/v1'
        try:
            from urllib.request import build_opener,ProxyHandler
            opener=build_opener(ProxyHandler({}));start=time.monotonic()
            while True:
                if self.process.poll() is not None:raise RuntimeError('Native service exited: '+(self.output/'service.log').read_text()[-14000:])
                try:
                    with opener.open(f'http://127.0.0.1:{self.port}/v1/models',timeout=3) as response:
                        if response.status==200:break
                except Exception:pass
                if time.monotonic()-start>self.timeout:raise TimeoutError('Native DLM readiness timed out')
                time.sleep(2)
            with opener.open(f'http://127.0.0.1:{self.port}/get_server_info',timeout=30) as response:info=json.load(response)
            if info.get('dllm_algorithm')!='GAMDecodeV2Block' or not info.get('disable_cuda_graph') or info.get('max_running_requests')!=1:raise ValueError('Native denoise service contract mismatch')
            self.loading['server_info']=info
            return self
        except BaseException:self.__exit__(*sys.exc_info());raise
    def infer(self,rgb_path,thermal,phrase):
        image_url,pair_id=build_carrier(rgb_path,thermal)
        return dict(self.request(image_url,phrase),pair_id=pair_id)
    def request(self,image_url,phrase):
        from urllib.request import Request,build_opener,ProxyHandler
        sys.path[:0]=[str(GA),str(ROOT/'scripts')]
        from grounding_anything.protocol import build_refer_bbox_prompt,validate_prompt_answer_pair
        from evaluate_groundanything_thermal_zenith import tokenizer_contract
        prompt=build_refer_bbox_prompt(phrase)
        payload=dict(model='groundinganything',temperature=0,top_p=1.0,max_tokens=512,skip_special_tokens=False,spaces_between_special_tokens=False,ignore_eos=True,stop=['<|box_end|>'],no_stop_trim=True,messages=[dict(role='user',content=[dict(type='image_url',image_url=dict(url=image_url)),dict(type='text',text=prompt)])],custom_params=dict(gam_dlm_single_target=tokenizer_contract(ROOT/'checkpoints/groundanything/tokenizer.json')))
        request=Request(self.base_url+'/chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
        from urllib.error import HTTPError
        try:
            with build_opener(ProxyHandler({})).open(request,timeout=600) as response:body=json.load(response)
        except HTTPError as exc:
            raise RuntimeError('Native DLM request rejected: '+exc.read().decode('utf8',errors='replace')) from exc
        choice=body['choices'][0];raw=choice.get('message',{}).get('content');finish=choice.get('finish_reason');error=None;coordinates=[]
        if not isinstance(raw,str) or finish!='stop':error='incomplete_or_nontext_response'
        else:
            try:
                entries=validate_prompt_answer_pair(prompt,raw,family='refer_bbox')
                coordinates=[[int(v) for v in box] for entry in entries for box in entry.coordinates or ()]
            except ValueError as exc:error=str(exc)
        return dict(prompt=prompt,raw_answer=raw,finish_reason=finish,parse_error=error,normalized_box=coordinates[0] if coordinates else None,all_normalized_boxes=coordinates,usage=body.get('usage'))
    def __exit__(self,*exc):
        if self.process is not None:
            with contextlib.suppress(ProcessLookupError):os.killpg(self.process.pid,signal.SIGTERM)
            try:self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):os.killpg(self.process.pid,signal.SIGKILL)
                self.process.wait(timeout=10)
            self.process=None
        if self.log is not None:self.log.close()
        if getattr(self,'temp',None):self.temp.cleanup()

if os.environ.get('GROUNDANYTHING_RGBT_SERVICE')=='1':
    sys.path[:0]=[str(GA/'vendor/sglang'),str(GA/'infer/engines'),str(GA),str(ROOT/'scripts'),str(ROOT)]
    install_native_hooks()
if __name__=='__main__':
    if '--serve' not in sys.argv:raise SystemExit('Use RGB-T evaluator')
    sys.argv.remove('--serve')
    from infer.sglang_server import main
    main()
