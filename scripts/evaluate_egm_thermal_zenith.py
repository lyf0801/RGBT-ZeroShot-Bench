#!/usr/bin/env python3
"""Thermal EGM evaluation: unchanged RGB request/prompt/parser, native SGLang."""
import argparse,asyncio,fcntl,hashlib,io,json,os,sys,tempfile,time
from pathlib import Path
import numpy as np
import torch,httpx
from PIL import Image
from openai import AsyncOpenAI
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
from evaluate_egm import infer_one,sha256_file,DATASETS,SPLITS
from egm_protocol import PROMPT_TEMPLATE,SAMPLING,parse_box,scale_bbox
from datasets.rgbt_grounding import split_path
from rexseek_resume import read_rows,append_row,atomic_json
from verify_mllm_zero_shot import box_iou_float32
HOME=Path(os.environ.get("ZENITH_HOME",str(ROOT.parents[1])))
DATA=HOME/"RGBTGrounding/dataset_and_pretrain_model/datasets/VG"
def source(a,name):
    p=a.data_root/"rgbtvg/rgbtvg-images/all/ir"/name
    if p.is_file(): return p
    if p.is_symlink():
        target=os.readlink(p)
        if target.startswith("../../"):
            moved=HOME/target[len("../../"):]
            if moved.is_file(): return moved
    raise FileNotFoundError(p)
def pixels(p):
    with Image.open(p) as im:
        mode=im.mode
        if mode not in ("L","RGB","RGBA"): raise ValueError(f"Unsupported thermal mode {mode}")
        x=np.asarray(im)
    x=x[...,0] if x.ndim==3 else x
    if x.dtype!=np.uint8 or x.ndim!=2: raise ValueError("Expected uint8 thermal channel")
    return np.ascontiguousarray(np.repeat(x[...,None],3,axis=2)),mode
def gt(rec):
    x,y,w,h=map(int,rec[2]); return [x,y,x+w,y+h]
async def run(a):
    if a.output.resolve().is_relative_to((ROOT/"runs/custom_official_rgb").resolve()): raise ValueError("RGB output protected")
    plans=[]; annotations={}; images={}
    for ds in a.datasets:
        for sp in a.splits:
            ann=split_path(a.split_root,ds,sp); recs=torch.load(ann,map_location="cpu",weights_only=False); total=len(recs)
            if a.limit: recs=recs[:a.limit]
            for rec in recs:
                images[str(rec[0])]=source(a,rec[0])
                if not str(rec[3]).strip(): raise ValueError("Empty phrase")
            annotations[f"{ds}/{sp}"]=sha256_file(ann); plans.append((ds,sp,recs,total))
    modes={}
    for p in images.values():
        with Image.open(p) as im:
            if im.mode not in ("L","RGB","RGBA"): raise ValueError(im.mode)
            modes[im.mode]=modes.get(im.mode,0)+1
    audit=dict(splits=len(plans),records=sum(len(p[2]) for p in plans),unique_thermal_images=len(images),storage_modes=modes,input_modality="T")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(a.output.parent/(a.output.name+".preflight.json"),audit); print(f"Preflight passed: {audit}",flush=True)
    if a.check_only: return
    integrity=json.loads((a.model_path/"integrity_verified.json").read_text())
    if integrity["revision"]!="f5bc2e9d12386875c827b10ec7fe396e8215d6d6": raise ValueError("Wrong weight revision")
    expected=set(json.loads((a.model_path/"model.safetensors.index.json").read_text())["weight_map"].values())
    if not expected.issubset(integrity["sha256"]): raise ValueError("Incomplete integrity manifest")
    for name,digest in integrity["sha256"].items():
        if sha256_file(a.model_path/name)!=digest: raise ValueError(f"Weight SHA mismatch {name}")
    protocol=dict(model="nvidia/EGM-8B",checkpoint_integrity=integrity,input_modality="T",thermal_representation="first_channel_repeat3_uint8",preprocessing="Original thermal repeated3 -> unchanged SGLang native processor; no external resize/pad",prompt=PROMPT_TEMPLATE,generation=dict(**SAMPLING,max_tokens=a.max_tokens),concurrency=a.concurrency,annotations=annotations,limit=a.limit,seed=42,precision="SGLang dtype auto, same RGB engine settings",selection="unchanged official parser/scaling; no GT selection",invalid_policy="miss, no retry",processor_config=json.loads((a.model_path/"preprocessor_config.json").read_text()),chat_template_sha256=sha256_file(a.model_path/"chat_template.jinja"),code_sha256={str(p.relative_to(ROOT)):sha256_file(p) for p in [Path(__file__),ROOT/"scripts/evaluate_egm.py",ROOT/"scripts/egm_protocol.py",ROOT/"vendor/EGM/verl/scripts/sglang_infer.py",ROOT/"vendor/EGM/verl/scripts/sglang_infer.sh"]})
    a.output.mkdir(parents=True,exist_ok=True)
    lock=(a.output/".evaluation.lock").open("a"); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pp=a.output/"protocol.json"
    if pp.exists():
        if json.loads(pp.read_text())!=protocol: raise ValueError("Protocol mismatch; refusing mixed predictions")
        if not a.resume: raise FileExistsError("Use --resume")
    else: atomic_json(pp,protocol)
    metrics={}
    with tempfile.TemporaryDirectory(prefix="egmt_",dir=os.environ["TMPDIR"]) as tmp:
        transport=httpx.AsyncClient(trust_env=False,timeout=a.timeout)
        async with AsyncOpenAI(base_url=a.base_url,api_key="none",http_client=transport,timeout=a.timeout,max_retries=0) as client:
            for ds,sp,recs,total in plans:
                path=a.output/ds/(sp+"_predictions.jsonl"); path.parent.mkdir(exist_ok=True)
                rows=read_rows(path,repair_tail=True); n=c50=c70=invalid=length=0; isum=0.
                if len(rows)>len(recs): raise ValueError("Too many cached predictions")
                for i,row in enumerate(rows):
                    rec=recs[i]; norm,route=parse_box(row["raw_answer"]); box=scale_bbox(norm,row["width"],row["height"]) if norm is not None else None
                    iou=box_iou_float32(box,gt(rec)) if box is not None else 0.
                    if (row["index"],row["filename"],row["caption"],row["gt_xyxy"],row.get("input_modality"))!=(i,rec[0],str(rec[3]),gt(rec),"T"): raise ValueError("Resume identity mismatch")
                    if box!=row["pred_xyxy"] or abs(iou-row["iou"])>1e-5: raise ValueError("Resume parser/IoU mismatch")
                    n+=1;c50+=iou>=.5;c70+=iou>=.7;invalid+=box is None;length+=row["finish_reason"]=="length";isum+=iou
                print(f"{ds}/{sp}: resuming {n}/{len(recs)}",flush=True); started=time.perf_counter()
                with path.open("a",encoding="utf-8") as stream:
                    for start in range(n,len(recs),a.concurrency):
                        wave=recs[start:start+a.concurrency]; prepared=[]
                        for j,rec in enumerate(wave):
                            arr,mode=pixels(source(a,rec[0])); p=Path(tmp)/f"image_{j}.png"; Image.fromarray(arr).save(p)
                            with Image.open(p) as im:
                                if not np.array_equal(arr,np.asarray(im)): raise ValueError("PNG pixel mismatch")
                            prepared.append((p,arr,mode))
                        results=await asyncio.gather(*(infer_one(client,a.model_name,p,str(rec[3]),a.max_tokens) for rec,(p,arr,mode) in zip(wave,prepared)))
                        for j,(rec,result,(_,arr,mode)) in enumerate(zip(wave,results,prepared)):
                            h,w=arr.shape[:2]; norm=result["normalized_box"]; box=scale_bbox(norm,w,h) if norm is not None else None; truth=gt(rec); iou=box_iou_float32(box,truth) if box is not None else 0.
                            append_row(stream,dict(index=start+j,filename=rec[0],caption=str(rec[3]),width=w,height=h,gt_xyxy=truth,pred_xyxy=box,iou=iou,input_modality="T",thermal_representation="first_channel_repeat3_uint8",thermal_storage_mode=mode,thermal_pixels_sha256=hashlib.sha256(arr.tobytes()).hexdigest(),**result))
                            n+=1;c50+=iou>=.5;c70+=iou>=.7;invalid+=box is None;length+=result["finish_reason"]=="length";isum+=iou
                            if n%20==0 or n==len(recs): print(f"{ds}/{sp} {n}/{len(recs)} Acc50={100*c50/n:.2f} Acc70={100*c70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s",flush=True)
                metrics.setdefault(ds,{})[sp]=dict(n=n,full_split_n=total,complete=n==total,correct50=c50,correct70=c70,invalid=invalid,length_stops=length,acc50=c50/max(n,1),acc70=c70/max(n,1),mean_iou=isum/max(n,1),prediction_file=str(path))
                atomic_json(a.output/"metrics.json",metrics)
    print(json.dumps(metrics,indent=2),flush=True)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--resume",action="store_true");p.add_argument("--check-only",action="store_true")
    p.add_argument("--model-path",type=Path,default=ROOT/"checkpoints/egm-8b");p.add_argument("--base-url",default="http://127.0.0.1:8138/v1");p.add_argument("--model-name",default="egm8b")
    p.add_argument("--data-root",type=Path,default=DATA/"image_data");p.add_argument("--split-root",type=Path,default=DATA/"ref_data_shuffled")
    p.add_argument("--datasets",nargs="+",choices=DATASETS,default=list(DATASETS));p.add_argument("--splits",nargs="+",choices=SPLITS,default=list(SPLITS))
    p.add_argument("--limit",type=int);p.add_argument("--concurrency",type=int,default=16);p.add_argument("--max-tokens",type=int,default=4096);p.add_argument("--timeout",type=float,default=900)
    a=p.parse_args()
    if min(a.concurrency,a.max_tokens,a.timeout)<=0 or (a.limit is not None and a.limit<=0): p.error("Positive limits required")
    asyncio.run(run(a))
if __name__=="__main__": main()
