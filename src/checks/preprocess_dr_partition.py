#!/usr/bin/env python3
"""Preprocess the frozen 28-patient d_r partition with upstream semantics."""
import csv, json, sys, tempfile, zipfile
from pathlib import Path
import nibabel as nib
import numpy as np

ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'third_party/ralmis_working/data'
sys.path.insert(0,str(DATA))
from brats18_data_loader import crop_or_pad_slice_to_size,crop_volume_allDim,normalise_image
manifest=ROOT/'data/manifests/deterministic_patient_manifest.csv'
archive=Path(__import__('os').environ.get('UGA_BRATS_ZIP',str(ROOT.parents[1]/'data/raw/brats2018/brats2018-v10.zip')))
out=ROOT/'results/real_smoke/preprocessed/BraTS2018/TrainingData'; vols=out/'volumes_2D/validation'; gts=out/'gts_2D/validation'
vols.mkdir(parents=True,exist_ok=True); gts.mkdir(parents=True,exist_ok=True)
rows=[r for r in csv.DictReader(manifest.open()) if r['ralmis_role']=='d_r']; mods=('t1','t1ce','t2','flair')
reports=[]
with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory() as td:
 for n,r in enumerate(rows,1):
  sub=r['subject_id']; grade=r['grade']; prefix=f'MICCAI_BraTS_2018_Data_Training/{grade}/{sub}/'
  paths={}
  for m in (*mods,'seg'):
   member=prefix+f'{sub}_{m}.nii'; z.extract(member,td); paths[m]=Path(td)/member
  arrays=[np.asanyarray(nib.load(paths[m]).dataobj) for m in mods]; rawmask=np.asanyarray(nib.load(paths['seg']).dataobj)
  image,mask=crop_volume_allDim(np.stack(arrays,3),rawmask); image=crop_or_pad_slice_to_size(image,(160,192,160),4); mask=crop_or_pad_slice_to_size(mask,(160,192,160)); image=normalise_image(image).astype(np.float32); mask=mask.astype(np.uint8)
  assert np.isfinite(image).all() and set(np.unique(mask)).issubset({0,1,2,4})
  for s in range(160): np.save(vols/f"{r['pat_id']}_slice_{s}.npy",image[:,:,s,:]); np.save(gts/f"{r['pat_id']}_slice_{s}.npy",mask[:,:,s])
  reports.append({'pat_id':r['pat_id'],'subject_id':sub,'grade':grade,'shape':list(image.shape),'labels':np.unique(mask).astype(int).tolist(),'finite':True}); print(f'[{n}/28] {r["pat_id"]} {sub}',flush=True)
(ROOT/'results/real_smoke/dr_preprocessing.json').write_text(json.dumps(reports,indent=2)+'\n')
