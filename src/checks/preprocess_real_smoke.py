#!/usr/bin/env python3
"""Run the upstream RALMIS preprocessing semantics on the frozen smoke cohort."""

import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_DATA = ROOT / "third_party/ralmis_working/data"
sys.path.insert(0, str(UPSTREAM_DATA))
from brats18_data_loader import crop_or_pad_slice_to_size, crop_volume_allDim, normalise_image  # noqa: E402

CASES = [
    ("pat_0", "HGG", "Brats18_2013_10_1"),
    ("pat_1", "HGG", "Brats18_2013_12_1"),
    ("pat_105", "LGG", "Brats18_2013_0_1"),
    # Required by the upstream DT3 environment: one acquisition subject and
    # the fixed state-subset subject. Both are in the primary train split.
    ("pat_13", "HGG", "Brats18_CBICA_ABM_1"),
    ("pat_71", "HGG", "Brats18_TCIA02_283_1"),
]
MODALITIES = ("t1", "t1ce", "t2", "flair")


def stats(a):
    return {"min": float(a.min()), "max": float(a.max()), "mean": float(a.mean())}


def main():
    smoke = ROOT / "results/real_smoke"
    raw = smoke / "raw_sample/MICCAI_BraTS_2018_Data_Training"
    out = smoke / "preprocessed/BraTS2018/TrainingData"
    volumes = out / "volumes_2D/train"
    gts = out / "gts_2D/train"
    volumes.mkdir(parents=True, exist_ok=True)
    gts.mkdir(parents=True, exist_ok=True)
    reports = []
    for pat_id, grade, subject in CASES:
        case = raw / grade / subject
        loaded = [np.asanyarray(nib.load(case / f"{subject}_{m}.nii").dataobj) for m in MODALITIES]
        mask_raw = np.asanyarray(nib.load(case / f"{subject}_seg.nii").dataobj)
        image_raw = np.stack(loaded, axis=3)
        image, mask = crop_volume_allDim(image_raw.copy(), mask_raw.copy())
        image = crop_or_pad_slice_to_size(image, (160, 192, 160), 4)
        mask = crop_or_pad_slice_to_size(mask, (160, 192, 160))
        image = normalise_image(image).astype(np.float32)
        mask = mask.astype(np.uint8)
        converted = np.where(mask == 4, 3, mask).astype(np.uint8)
        for z in range(160):
            np.save(volumes / f"{pat_id}_slice_{z}.npy", image[:, :, z, :])
            np.save(gts / f"{pat_id}_slice_{z}.npy", mask[:, :, z])
        report = {
            "patient_id": pat_id, "subject_id": subject, "grade": grade,
            "modalities": list(MODALITIES), "raw_shape": list(image_raw.shape),
            "raw_modality_stats": {m: stats(a) for m, a in zip(MODALITIES, loaded)},
            "raw_spacing": list(map(float, nib.load(case / f"{subject}_t1.nii").header.get_zooms()[:3])),
            "raw_orientation": "".join(nib.aff2axcodes(nib.load(case / f"{subject}_t1.nii").affine)),
            "processed_volume_shape": list(image.shape),
            "processed_slice_shape": [160, 192, 4],
            "processed_modality_stats": {m: stats(image[..., i]) for i, m in enumerate(MODALITIES)},
            "labels_before_conversion": np.unique(mask).astype(int).tolist(),
            "labels_after_conversion": np.unique(converted).astype(int).tolist(),
            "slices_produced": 160,
            "foreground_voxels": int(np.count_nonzero(mask)),
            "finite": bool(np.isfinite(image).all()),
            "nonzero_voxels_by_modality": {m: int(np.count_nonzero(image[..., i])) for i, m in enumerate(MODALITIES)},
        }
        reports.append(report)
    (smoke / "preprocessing_patient.json").write_text(json.dumps(reports[0], indent=2) + "\n")
    (smoke / "preprocessing_small_batch.json").write_text(json.dumps(reports[:3], indent=2) + "\n")
    (smoke / "preprocessing_environment_cases.json").write_text(json.dumps(reports[3:], indent=2) + "\n")
    print(json.dumps({"patients": len(reports), "output": str(out), "all_finite": all(r["finite"] for r in reports)}, indent=2))


if __name__ == "__main__":
    main()
