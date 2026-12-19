#!/usr/bin/env python3
"""Materialize the frozen 285-patient RALMIS protocol from the verified ZIP."""
import csv,sys,tempfile,zipfile
from pathlib import Path
import nibabel as nib
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'third_party/ralmis_working/data'))
from brats18_data_loader import crop_or_pad_slice_to_size,crop_volume_allDim,normalise_image
rows=list(csv.DictReader((ROOT/'data/manifests/deterministic_patient_manifest.csv').open())); archive=Path(__import__('os').environ.get('UGA_BRATS_ZIP',str(ROOT.parents[1]/'data/raw/brats2018/brats2018-v10.zip'))); base=ROOT/'data/processed/BraTS2018/TrainingData'; mods=('t1','t1ce','t2','flair')
for split in ('train','test','validation'):
 for kind in ('volumes_2D','gts_2D'): (base/kind/split).mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(archive) as z,tempfile.TemporaryDirectory() as td:
 for n,r in enumerate(rows,1):
  split=r['primary_split']; pid=r['pat_id']; vo=base/'volumes_2D'/split; go=base/'gts_2D'/split
  if all((vo/f'{pid}_slice_{s}.npy').exists() and (go/f'{pid}_slice_{s}.npy').exists() for s in range(160)):
   print(f'[{n}/285] {pid} cached',flush=True); continue
  sub=r['subject_id']; prefix=f'MICCAI_BraTS_2018_Data_Training/{r["grade"]}/{sub}/'; paths={}
  for m in (*mods,'seg'): member=prefix+f'{sub}_{m}.nii'; z.extract(member,td); paths[m]=Path(td)/member
  arrays=[np.asanyarray(nib.load(paths[m]).dataobj) for m in mods]; mask=np.asanyarray(nib.load(paths['seg']).dataobj); image,mask=crop_volume_allDim(np.stack(arrays,3),mask); image=crop_or_pad_slice_to_size(image,(160,192,160),4); mask=crop_or_pad_slice_to_size(mask,(160,192,160)); image=normalise_image(image).astype(np.float32); mask=mask.astype(np.uint8)
  assert np.isfinite(image).all() and set(np.unique(mask)).issubset({0,1,2,4})
  for s in range(160): np.save(vo/f'{pid}_slice_{s}.npy',image[:,:,s,:]); np.save(go/f'{pid}_slice_{s}.npy',mask[:,:,s])
  print(f'[{n}/285] {pid} {split}',flush=True)
