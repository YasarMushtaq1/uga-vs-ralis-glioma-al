#!/usr/bin/env python3
import csv, json, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]; CODE=ROOT/'third_party/ralmis_working'; SMOKE=ROOT/'results/real_smoke'
sys.path.insert(0,str(CODE)); sys.argv=['smoke','--dataset','brats18']
from models.fpn_bayesian import FPN50_bayesian

def main():
 torch.manual_seed(0); base=SMOKE/'preprocessed/BraTS2018/TrainingData'; dev='cuda'
 model=FPN50_bayesian(4,pretrained=False).to(dev); opt=torch.optim.SGD(model.parameters(),lr=.01)
 img=np.load(base/'volumes_2D/train/pat_13_slice_80.npy'); gt=np.load(base/'gts_2D/train/pat_13_slice_80.npy'); gt=np.where(gt==4,3,gt)
 x=torch.from_numpy(img).permute(2,0,1).unsqueeze(0).float().to(dev); y=torch.from_numpy(gt).unsqueeze(0).long().to(dev)
 torch.cuda.reset_peak_memory_stats(); model.train(); t=time.perf_counter(); logits,_=model(x); loss=torch.nn.functional.cross_entropy(logits,y); loss.backward(); opt.step(); train_s=time.perf_counter()-t
 probs=torch.softmax(logits.detach(),1)
 seg={'patient_id':'pat_13','slice_id':'pat_13_slice_80','input_shape':list(x.shape),'target_shape':list(y.shape),'logit_shape':list(logits.shape),'probability_shape':list(probs.shape),'prediction_shape':list(probs.argmax(1).shape),'loss':float(loss),'probability_min':float(probs.min()),'probability_max':float(probs.max()),'finite':bool(torch.isfinite(logits).all()),'forward_backward_optimizer_seconds':train_s,'peak_vram_mb':torch.cuda.max_memory_allocated()/1048576}
 (SMOKE/'segmentation_real_step.json').write_text(json.dumps(seg,indent=2)+'\n')
 rows=[]; model.eval(); model.apply(lambda m: m.train() if type(m) is torch.nn.Dropout else None); uga_start=time.perf_counter()
 for z in (80,81,82):
  a=np.load(base/f'volumes_2D/train/pat_13_slice_{z}.npy'); xx=torch.from_numpy(a).permute(2,0,1).unsqueeze(0).float().to(dev)
  draws,_=model(xx,bayesian=True,n_iter=20); p=torch.softmax(torch.cat(draws),1); ep=p.mean(0); predictive=-(ep*torch.log(ep+1e-10)).sum(0); expected=-(p*torch.log(p+1e-10)).sum(1).mean(0); uga=predictive-expected
  delta=float((p[1:]-p[:-1]).abs().max())
  rows.append({'slice_id':f'pat_13_slice_{z}','patient_id':'pat_13','predictive_entropy_mean':float(predictive.mean()),'expected_entropy_mean':float(expected.mean()),'uga_mean':float(uga.mean()),'uga_min':float(uga.min()),'uga_max':float(uga.max()),'mc_max_consecutive_difference':delta,'mc_passes':20,'finite':bool(torch.isfinite(uga).all())})
 with (SMOKE/'uga_real_scores.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
 runtime=json.loads((SMOKE/'gpu_runtime.json').read_text()); runtime.update({'segmentation_step_seconds':train_s,'uga_3_slices_seconds':time.perf_counter()-uga_start,'combined_peak_vram_mb':torch.cuda.max_memory_allocated()/1048576}); (SMOKE/'gpu_runtime.json').write_text(json.dumps(runtime,indent=2)+'\n')
 print(json.dumps({'segmentation':seg,'uga':rows},indent=2))
if __name__=='__main__': main()
