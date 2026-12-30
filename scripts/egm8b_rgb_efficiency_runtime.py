"""Use the original EGM OpenAI request unchanged after file-byte delivery."""
import ast
import asyncio
import base64
from collections import Counter
import gzip
import inspect
import json
import mimetypes
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import textwrap
import time

import httpx
from openai import AsyncOpenAI
import evaluate_egm as native

ROOT=Path(__file__).resolve().parents[1]


def adapted_request():
    tree=ast.parse(textwrap.dedent(inspect.getsource(native.infer_one)))
    method=tree.body[0]
    expected=ast.parse("encoded = base64.b64encode(path.read_bytes()).decode('ascii')").body[0]
    if ast.dump(method.body[0])!=ast.dump(expected):
        raise ValueError('Original EGM image byte delivery changed')
    method.args.args.insert(3,ast.arg(arg='encoded'))
    method.body=method.body[1:]
    ast.fix_missing_locations(tree)
    namespace=dict(vars(native))
    exec(compile(tree,'<unchanged_egm_request_without_file_delivery>','exec'),namespace)
    return namespace['infer_one']

infer_one=adapted_request()


def encode_original(path):
    return base64.b64encode(path.read_bytes()).decode('ascii')


class Runtime:
    def __init__(self,checkpoint,output):
        self.checkpoint=Path(checkpoint);self.output=Path(output)
        self.process=None;self.client=None;self.log=None

    async def __aenter__(self):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0));self.port=sock.getsockname()[1]
        self.url=f'http://127.0.0.1:{self.port}'
        self.control=self.output/'service_control.json'
        self.control.write_text('{}\n')
        env=os.environ.copy()
        env.update(EGM_RGB_EFFICIENCY_SERVICE='1',EGM_RGB_EFFICIENCY_CONTROL=str(self.control))
        # Same native historical launch arguments; no smaller CUDA graph cap,
        # attention override, disabled sampling backend or disabled radix cache.
        self.command=[sys.executable,'-u',str(ROOT/'scripts/egm8b_rgb_efficiency_service.py'),
            '--model-path',str(self.checkpoint),'--served-model-name','egm8b',
            '--chat-template',str(self.checkpoint/'chat_template.jinja'),
            '--host','127.0.0.1','--port',str(self.port),'--nnodes','1','--node-rank','0',
            '--dp-size','1','--tp-size','1','--dtype','auto','--mem-fraction-static','0.8','--random-seed','42']
        self.log=(self.output/'service.log').open('ab',buffering=0)
        self.process=subprocess.Popen(self.command,cwd=ROOT/'vendor/EGM',env=env,
            stdout=self.log,stderr=subprocess.STDOUT,start_new_session=True)
        self.http=httpx.AsyncClient(trust_env=False,timeout=900)
        try:
            began=time.monotonic()
            while True:
                if self.process.poll() is not None:
                    raise RuntimeError(f'Native EGM service exited {self.process.returncode}: '+(self.output/'service.log').read_text(errors='replace')[-10000:])
                try:
                    response=await self.http.get(self.url+'/health',timeout=3)
                    if response.status_code==200:break
                except httpx.HTTPError:pass
                if time.monotonic()-began>1200:raise TimeoutError('Native EGM startup exceeded original1200s timeout')
                await asyncio.sleep(2)
            self.client=AsyncOpenAI(base_url=self.url+'/v1',api_key='none',timeout=900,max_retries=0,
                http_client=httpx.AsyncClient(trust_env=False,timeout=900,
                    limits=httpx.Limits(max_connections=3,max_keepalive_connections=1)))
            return self
        except BaseException:
            await self.__aexit__(*sys.exc_info());raise

    async def info(self,reset_token=None,clear_visual_token=None):
        if reset_token is not None or clear_visual_token is not None:
            temp=self.control.with_suffix('.tmp')
            command=json.loads(self.control.read_text())
            if reset_token is not None:command['reset_peak_token']=reset_token
            if clear_visual_token is not None:command['clear_visual_cache_token']=clear_visual_token
            temp.write_text(json.dumps(command))
            temp.replace(self.control)
        response=await self.http.get(self.url+'/get_server_info')
        response.raise_for_status()
        return response.json()

    async def infer(self,path,encoded,caption):
        return await infer_one(self.client,'egm8b',path,encoded,caption,4096)

    async def post(self,endpoint,data=None):
        response=await self.http.post(self.url+endpoint,json=data)
        response.raise_for_status()
        return response.text

    async def __aexit__(self,*exc):
        if self.client is not None:await self.client.close()
        if getattr(self,'http',None):await self.http.aclose()
        if self.process is not None:
            try:os.killpg(self.process.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            for _ in range(100):
                if self.process.poll() is not None:break
                await asyncio.sleep(.1)
            if self.process.poll() is None:
                try:os.killpg(self.process.pid,signal.SIGKILL)
                except ProcessLookupError:pass
            await asyncio.to_thread(self.process.wait)
        if self.log is not None:self.log.close()


def trace_macs(directory):
    """Count only supported matrix operations from native profiler input shapes.

    CUDA-graph replay/custom FlashInfer kernels have no certified shape-based
    MAC estimate here and are explicitly left unsupported, never guessed.
    """
    counted=Counter();unsupported=Counter();files=[]
    for path in sorted(Path(directory).glob('*.trace.json.gz')):
        files.append(str(path))
        with gzip.open(path,'rt') as stream:trace=json.load(stream)
        for event in trace.get('traceEvents',[]):
            if event.get('cat')!='cpu_op':continue
            name=event.get('name','')
            shapes=event.get('args',{}).get('Input Dims',[])
            value=None
            try:
                if name=='aten::mm':
                    a,b=shapes[:2]
                    if len(a)==len(b)==2 and a[1]==b[0]:value=a[0]*a[1]*b[1]
                elif name=='aten::bmm':
                    a,b=shapes[:2]
                    if len(a)==len(b)==3 and a[0]==b[0] and a[2]==b[1]:value=a[0]*a[1]*a[2]*b[2]
                elif name=='aten::addmm':
                    a,b=shapes[1:3]
                    if len(a)==len(b)==2 and a[1]==b[0]:value=a[0]*a[1]*b[1]
            except (TypeError,ValueError,IndexError):pass
            if value is not None:counted[name]+=value
            else:unsupported[name]+=1
    total=sum(counted.values())
    return dict(status='partial' if total else 'no_supported_mac_estimate',
        gmacs=total/1e9 if total else None,gflops=2*total/1e9 if total else None,
        counted_mac_operators=dict(counted),unsupported_operations=dict(unsupported),
        native_profile_trace_files=files,
        coverage_note='PARTIAL native scheduler trace only; supported mm/bmm/addmm; CUDA graphs, fused attention and custom kernels not certified')
