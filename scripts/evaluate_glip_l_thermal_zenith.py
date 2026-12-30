#!/usr/bin/env python3
"""Thermal GLIP-L, preserving historical RGB MMDetection GLIP implementation."""
import argparse,fcntl,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT / 'adapters/glip'
sys.path[:0]=[str(SOURCE),str(ROOT),str(ROOT/"scripts")]
import eval_glip_zeroshot as native
from mmcv.transforms import BaseTransform
from mmdet.registry import DATASETS,MODELS,TRANSFORMS
from mmdet.utils import register_all_modules
from rexseek_resume import atomic_json,read_rows,append_row
from groundbench_paths import relocated_image
HOME=Path(os.environ.get("ZENITH_HOME",str(ROOT.parents[1])))
DATA=HOME/"RGBTGrounding/dataset_and_pretrain_model/datasets/VG"
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda:f.read(8*1024**2),b""):h.update(block)
    return h.hexdigest()
def resolve(p):
    p=Path(p)
    if p.is_file(): return p
    if p.is_symlink():
        moved = relocated_image(p)
        if moved is not None: return moved
        old=os.readlink(p)
        if old.startswith("../../"):
            moved=HOME/old[len("../../"):]
            if moved.is_file():return moved
    raise FileNotFoundError(p)
def pixels(p):
    with Image.open(resolve(p)) as im:
        mode=im.mode
        if mode not in ("L","RGB","RGBA"):raise ValueError(mode)
        x=np.asarray(im)
    x=x[...,0] if x.ndim==3 else x
    if x.ndim!=2 or x.dtype!=np.uint8:raise ValueError("Expected stored uint8 thermal channel")
    return np.ascontiguousarray(np.repeat(x[...,None],3,axis=2)),mode
@TRANSFORMS.register_module()
class LoadOnlyThermalZenith(BaseTransform):
    def transform(self,r):
        x,mode=pixels(r["img_path2"])
        if x.shape[:2]!=(r["height"],r["width"]):raise ValueError("Thermal/annotation shape mismatch")
        # Native six-channel container; only the thermal half enters extract_feat.
        r["img"]=np.concatenate([x,x],axis=2);r["img_shape"]=x.shape[:2];r["ori_shape"]=x.shape[:2]
        r["scale_factor"]=(1.,1.);r["flip"]=False;r["flip_direction"]=None
        return r
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--resume",action="store_true");p.add_argument("--check-only",action="store_true")
    p.add_argument("--datasets",nargs="+",choices=["flir","m3fd","mfad"],default=["flir","m3fd","mfad"])
    p.add_argument("--splits",nargs="+",choices=["train","val","test","testA","testB","testC"],default=["train","val","test","testA","testB","testC"])
    p.add_argument("--limit",type=int);p.add_argument("--device",default="cuda:0");p.add_argument("--data-root",type=Path,default=DATA)
    a=p.parse_args()
    if a.limit is not None and a.limit<1:p.error("Positive limit required")
    if (ROOT/"runs/custom_official_rgb").resolve() in a.output.resolve().parents:p.error("RGB output protected")
    torch.set_num_threads(4);torch.manual_seed(42);register_all_modules(init_default_scope=True)
    import rgbt_glip.zeroshot
    from rgbt_glip.data import annotation_path
    from rgbt_glip.metric import RGBTGroundingMetric,groundbench_iou
    from glip_pipeline import pipeline
    plans=[];annotations={};images={}
    for ds in a.datasets:
        for sp in a.splits:
            ann=annotation_path(str(a.data_root),ds,sp); recs=torch.load(ann,map_location="cpu",weights_only=False);total=len(recs)
            if a.limit:recs=recs[:a.limit]
            for rec in recs:
                images[str(rec[0])]=resolve(a.data_root/"image_data/rgbtvg/rgbtvg-images/all/ir"/rec[0])
                if not str(rec[3]).strip():raise ValueError("Empty expression")
            annotations[f"{ds}/{sp}"]=sha(ann);plans.append((ds,sp,recs,total))
    modes={}
    for path in images.values():
        with Image.open(path) as im:
            if im.mode not in ("L","RGB","RGBA"):raise ValueError(im.mode)
            modes[im.mode]=modes.get(im.mode,0)+1
    audit=dict(splits=len(plans),records=sum(len(x[2]) for x in plans),unique_thermal_images=len(images),storage_modes=modes,input_modality="T")
    a.output.parent.mkdir(parents=True,exist_ok=True);atomic_json(a.output.parent/(a.output.name+".preflight.json"),audit);print(f"Preflight passed: {audit}",flush=True)
    if a.check_only:return
    checkpoint=ROOT/"checkpoints"/native.WEIGHTS["l"][0];digest=native.checked_checkpoint(checkpoint,"l")
    cfgargs=argparse.Namespace(short_edge=800,max_edge=1333,batch_size=1,log_interval=20,workers=0,model_size="l",bert_path=ROOT/"checkpoints/bert-base-uncased")
    cfg=native.make_config(cfgargs)
    sources=[Path(__file__),SOURCE/"eval_glip_zeroshot.py",SOURCE/"rgbt_glip/data.py",SOURCE/"rgbt_glip/model.py",SOURCE/"rgbt_glip/zeroshot.py",SOURCE/"rgbt_glip/metric.py",SOURCE/"glip_pipeline.py"]
    protocol=dict(model="GLIP-L",checkpoint_sha256=digest,input_modality="T",thermal_representation="first_channel_repeat3_uint8",precision="FP32 same historical RGB",resize="Pillow short800 max1333, original GLIP rounding/normalization/padding",text="original whole expression, native token spans and right truncation256",selection="native top model score, clip original extent, no GT selection",metric="unchanged native float64 continuous IoU >=0.5/0.7",annotations=annotations,limit=a.limit,sources={str(p):sha(p) for p in sources},config=cfg.to_dict())
    a.output.mkdir(parents=True,exist_ok=True);lock=(a.output/".evaluation.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pp=a.output/"protocol.json"
    if pp.exists():
        if not a.resume:raise FileExistsError("Use --resume")
        if json.loads(pp.read_text())!=json.loads(json.dumps(protocol)):raise ValueError("Protocol mismatch")
    else:atomic_json(pp,protocol)
    model=None;metrics={}
    for ds,sp,recs,total in plans:
        predpath=a.output/("rgbtvg_"+ds)/(sp+"_predictions.jsonl");predpath.parent.mkdir(exist_ok=True)
        rows=read_rows(predpath,repair_tail=True);n=c50=c70=invalid=0;isum=0.
        if len(rows)>len(recs):raise ValueError("Too many cached predictions")
        for i,row in enumerate(rows):
            rec=recs[i];x,y,w,h=map(int,rec[2]);gt=[x,y,x+w,y+h]
            if (row["index"],row["filename"],row["caption"],row["gt_xyxy"],row.get("input_modality"))!=(i,rec[0],str(rec[3]),gt,"T"):raise ValueError("Resume identity mismatch")
            box=row["pred_xyxy"];iou=groundbench_iou(box,gt) if box is not None else 0.
            if abs(iou-row["iou"])>1e-8:raise ValueError("Resume IoU mismatch")
            n+=1;c50+=iou>=.5;c70+=iou>=.7;invalid+=box is None;isum+=iou
        print(f"rgbtvg_{ds}/{sp}: resuming {n}/{len(recs)}",flush=True)
        if n<len(recs) and model is None:
            model=MODELS.build(cfg.model);loaded=model.load_rgbt_checkpoint(checkpoint,write_audit=False)
            if loaded["source_kind"]!="single_rgb_glip":raise ValueError("Not original pretrained GLIP")
            model.requires_grad_(False).eval().to(a.device);model.set_input_mode("t")
            atomic_json(a.output/"checkpoint_audit.json",loaded);atomic_json(a.output/"parameter_counts.json",native.parameter_counts(model))
        if n<len(recs):
            pipe=pipeline(800,1333,False);pipe[0]=dict(type="LoadOnlyThermalZenith")
            dataset=DATASETS.build(dict(type="RGBTGroundingDataset",data_root=str(a.data_root),dataset=ds,split=sp,test_mode=True,data_prefix=dict(img="image_data/rgbtvg/rgbtvg-images/all/ir",img2="image_data/rgbtvg/rgbtvg-images/all/ir"),pipeline=pipe))
            model.text_audit_path=str(predpath.parent/(sp+"_text_truncation.jsonl"));model._text_truncation_seen.clear()
            metric=RGBTGroundingMetric();started=time.perf_counter()
            with predpath.open("a",encoding="utf-8") as stream,torch.inference_mode():
                for i in range(n,len(recs)):
                    item=dataset[i]; batch={k:[v] for k,v in item.items()}; outputs=model.test_step(batch);metric.process(batch,outputs);result=metric.results.pop()
                    rec=recs[i];array,mode=pixels(images[str(rec[0])]);box=result["bbox_pred"];iou=result["iou"]
                    append_row(stream,dict(index=i,filename=rec[0],caption=str(rec[3]),width=array.shape[1],height=array.shape[0],gt_xyxy=result["bbox_gt"],pred_xyxy=box,score=result["score"],iou=iou,input_modality="T",thermal_representation="first_channel_repeat3_uint8",thermal_storage_mode=mode,thermal_pixels_sha256=hashlib.sha256(array.tobytes()).hexdigest()))
                    n+=1;c50+=iou>=.5;c70+=iou>=.7;invalid+=box is None;isum+=iou
                    if n%20==0 or n==len(recs):print(f"rgbtvg_{ds}/{sp} {n}/{len(recs)} Acc50={100*c50/n:.2f} Acc70={100*c70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s",flush=True)
            del dataset
        metrics.setdefault("rgbtvg_"+ds,{})[sp]=dict(n=n,full_split_n=total,complete=n==total,correct50=c50,correct70=c70,invalid=invalid,acc50=c50/max(n,1),acc70=c70/max(n,1),mean_iou=isum/max(n,1),prediction_file=str(predpath))
        atomic_json(a.output/"metrics.json",metrics)
    print(json.dumps(metrics,indent=2),flush=True)
if __name__=="__main__":main()
