#!/usr/bin/env python3
import json,sys
from pathlib import Path
import sys as _s;_s.path.insert(0,str(Path(__file__).resolve().parent))
from rexseek_resume import atomic_json,read_rows
from verify_mllm_zero_shot import box_iou_float32
r=Path(sys.argv[1]);m=json.loads((r/'metrics.json').read_text());checks={}
for ds,sps in m.items():
 checks[ds]={}
 for sp,e in sps.items():
  rows=read_rows(r/ds/f'{sp}_predictions.jsonl');c50=c70=inv=0
  for x in rows:
   i=box_iou_float32(x['pred_xyxy'],x['gt_xyxy']) if x['pred_xyxy'] else 0.;assert abs(i-x['iou'])<1e-5;c50+=i>=.5;c70+=i>=.7;inv+=x['pred_xyxy'] is None
  a={'n':len(rows),'correct50':c50,'correct70':c70,'acc50':c50/max(len(rows),1),'acc70':c70/max(len(rows),1),'invalid':inv};assert all(abs(float(a[k])-float(e[k]))<1e-9 for k in a);checks[ds][sp]=a
atomic_json(r/'independent_verification.json',{'run_dir':str(r),'status':'passed','metrics':checks});print('verification passed')
