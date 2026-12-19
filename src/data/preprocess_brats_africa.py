#!/usr/bin/env python3
"""Preprocess the BraTS-Africa glioma cohort into the RALMIS 2-D slice format.

Same protocol as BraTS2018: modality order T1, T1ce, T2, FLAIR; crop to the
non-zero box; centre crop/pad to 160x192x160; z-normalise each modality over
non-zero voxels; save 160 axial slices per patient. BraTS-2023 labels are
already {0,1,2,3} (NCR, ED, ET), so no 4->3 mapping is needed.

Split: patients sorted lexicographically, then the unchanged upstream rule
(i%2==0 train, else i%5==0 validation, else test). Within train: first patient
d_s, next three d_t, rest d_v -- the same roles as the BraTS2018 run.
"""
import csv, hashlib, json, sys
from pathlib import Path
import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "ralmis" / "data"))
from brats18_data_loader import crop_or_pad_slice_to_size, crop_volume_allDim, normalise_image  # noqa: E402

SRC = Path(sys.argv[1])          # .../BraTS-Africa/95_Glioma
OUT = Path(sys.argv[2])          # processed root (contains TrainingData/)
MODS = ("t1n", "t1c", "t2w", "t2f")   # = T1, T1ce, T2, FLAIR

def split_of(i):
    if i % 2 == 0:
        return "train"
    if i % 5 == 0:
        return "validation"
    return "test"

subjects = sorted(p.name for p in SRC.iterdir() if p.is_dir())
rows, train_ids = [], []
for i, sub in enumerate(subjects):
    pid = f"pat_{i}"
    sp = split_of(i)
    rows.append({"index": i, "subject_id": sub, "pat_id": pid, "primary_split": sp})
    if sp == "train":
        train_ids.append(pid)

roles = {"d_s": train_ids[:1], "d_t": train_ids[1:4], "d_v": train_ids[4:]}
for r in rows:
    r["role"] = next((k for k, v in roles.items() if r["pat_id"] in v), "d_r" if r["primary_split"] == "validation" else "test")

base = OUT / "TrainingData"
for s in ("train", "test", "validation"):
    for k in ("volumes_2D", "gts_2D"):
        (base / k / s).mkdir(parents=True, exist_ok=True)

for n, r in enumerate(rows, 1):
    pid, sp, sub = r["pat_id"], r["primary_split"], r["subject_id"]
    vo, go = base / "volumes_2D" / sp, base / "gts_2D" / sp
    if all((vo / f"{pid}_slice_{z}.npy").exists() for z in range(160)):
        print(f"[{n}/{len(rows)}] {pid} cached", flush=True)
        continue
    d = SRC / sub
    arrays = [np.asanyarray(nib.load(d / f"{sub}-{m}.nii.gz").dataobj).astype(np.float32) for m in MODS]
    mask = np.asanyarray(nib.load(d / f"{sub}-seg.nii.gz").dataobj)
    image, mask = crop_volume_allDim(np.stack(arrays, 3), mask)
    image = crop_or_pad_slice_to_size(image, (160, 192, 160), 4)
    mask = crop_or_pad_slice_to_size(mask, (160, 192, 160))
    image = normalise_image(image).astype(np.float32)
    mask = np.rint(mask).astype(np.uint8)
    assert np.isfinite(image).all(), sub
    labels = set(np.unique(mask).tolist())
    assert labels.issubset({0, 1, 2, 3}), (sub, labels)
    for z in range(160):
        np.save(vo / f"{pid}_slice_{z}.npy", image[:, :, z, :])
        np.save(go / f"{pid}_slice_{z}.npy", mask[:, :, z])
    print(f"[{n}/{len(rows)}] {pid} {sp} {sub} labels={sorted(labels)}", flush=True)

# split file in the exact format RALMIS loads ('pat_N.npy' names)
splits = {k: [f"{p}.npy" for p in v] for k, v in roles.items()}
np.save(OUT / "brats_africa_pat_img_splits_DT3.npy", splits)
with (OUT / "patient_manifest.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
counts = {k: sum(r["role"] == k for r in rows) for k in ("d_s", "d_t", "d_v", "d_r", "test")}
digest = hashlib.sha256((OUT / "patient_manifest.csv").read_bytes()).hexdigest()
(OUT / "split_summary.json").write_text(json.dumps({"patients": len(rows), "counts": counts, "manifest_sha256": digest}, indent=2))
print("split counts:", counts)
