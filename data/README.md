# Data provenance and access

**No imaging data is included in this package.** The only data-derived files are
the patient splits in `splits/` (public subject IDs and their assigned roles)
and the result files under `results/`. Two datasets are used: BraTS2018 (main
benchmark) and BraTS-Africa (external check, last section).

## Source

| Item | Value |
|---|---|
| Dataset | BraTS 2018 training cohort (Multimodal Brain Tumor Segmentation Challenge) |
| Owner / curators | BraTS organizers: CBICA, University of Pennsylvania, with contributing institutions; TCGA-GBM/LGG labels by Bakas et al. |
| Version / date | BraTS 2018 training release (MICCAI 2018). Local copy: `brats2018-v10.zip` (archive name as received) |
| Content | 285 patients (210 HGG, 75 LGG); T1, T1ce, T2, FLAIR and expert segmentation, NIfTI, co-registered, 1 mm isotropic, skull-stripped |
| Labels | 0 background; 1 necrotic/non-enhancing core; 2 edema; 4 enhancing tumor (mapped to class 3 by the loader) |
| License / terms | BraTS data-use terms of the organizers; TCGA-derived scans also fall under the TCIA data-usage policy. Users must cite Menze et al. 2015 (IEEE TMI), Bakas et al. 2017 (Sci. Data) and Bakas et al. 2018 (arXiv:1811.02629). Redistribution is not permitted, so the data is excluded here. |
| Access path | Register and request access through the BraTS 2018 page of the CBICA/University of Pennsylvania (https://www.med.upenn.edu/sbia/brats2018/data.html). Place the archive anywhere and set `UGA_BRATS_ZIP` to its path. |
| Stable identifier | Subject IDs are listed in `splits/brats2018/deterministic_patient_manifest.csv` (SHA-256 `4618591f06e5a99a07bd5308a1e80f4d81eb308b67c563eb2f5750aec9c7fd5d`). The SHA-256 of the raw archive was not recorded. |

## Expected archive layout

```
MICCAI_BraTS_2018_Data_Training/
├── HGG/<subject>/<subject>_{t1,t1ce,t2,flair,seg}.nii
└── LGG/<subject>/<subject>_{t1,t1ce,t2,flair,seg}.nii
```

All 285 subjects and all 1,425 files must be present (`brats2018_dataset_audit.md`).

## Exclusion rules

No patient was excluded. Every subject with all four modalities and a
segmentation is used. Subjects outside the BraTS 2018 training cohort, including
the official validation and test sets that have no public labels, are not used.

## Split and leakage controls

- **Deterministic split.** Subjects are sorted lexicographically by
  (grade, subject ID). The unchanged upstream modulo rule then assigns the
  primary split: index % 2 == 0 → train; otherwise index % 5 == 0 → validation;
  otherwise test. Within train, the upstream DT3 roles give d_s = 1, d_t = 3 and
  d_v = 139 patients. Validation (d_r) has 28 patients and test has 114. No random
  draw is involved.
- **Role use.** UGA and RALIS acquire only from d_v. The RALIS agent trains on
  d_t with the state set d_s. Validation, the RL reward and checkpoint selection
  use only d_r. The 114 test patients are evaluated once per method, after
  training.
- **Audits.** `results/R02_brats2018_uga/leakage_audit.json` and the `COMPLETE.json`
  files confirm that every acquired region came from d_v, with zero duplicates
  and zero cross-partition leakage.

## Preprocessing order

Applied per patient and per volume:

1. Crop to the non-zero bounding box.
2. Centrally crop or pad to 160 × 192 × 160.
3. Z-normalize each modality over its non-zero voxels, keeping background at zero.
4. Save 160 axial slices, each with four channels.

Training uses 128 × 128 region-centered crops. Every step uses only that
patient's own volume. No statistic is fitted on other patients or across the
dataset, so test data cannot leak into preprocessing.

## BraTS-Africa (external cohort, runs R05-R07)

| Item | Value |
|---|---|
| Dataset | BraTS-Africa: Expanding the BraTS data to include African populations, version 1 |
| Owner / curators | Adewole et al., BraTS-Africa / Medical Artificial Intelligence lab (Nigeria) and the BraTS organizers; hosted by The Cancer Imaging Archive (TCIA) |
| Stable identifier | doi:10.7937/v8h6-8x67; paper arXiv:2305.19369 |
| Content | 146 patients, pre-operative MRI collected 2010-2022 at centers in Nigeria on 1.5 T scanners. Two folders: `95_Glioma` and `51_OtherNeoplasms`. T1n, T1c, T2w, T2f and segmentation, NIfTI, SRI24-registered, 1 mm isotropic, skull-stripped, 240 x 240 x 155 |
| Labels | 0 background; 1 non-enhancing tumor core; 2 surrounding FLAIR hyperintensity (edema); 3 enhancing tumor. No remapping needed |
| License | CC BY 4.0 (cite the TCIA DOI and the arXiv paper). The images are still not redistributed here, to keep the package small and limited to student work |
| Access path | Download from the TCIA collection page with the NBIA Data Retriever or the direct download link |

**Exclusion rule.** Only the 95 glioma patients are used. The 51 patients with
other neoplasms are excluded, because the task is glioma sub-region segmentation.

**Split.** `splits/brats_africa/patient_manifest.csv` (SHA-256
`d1ea4d5a4520ef74bdc23bb07ae4c8af8662e1c8370bf3c175d737fb2685fe30`). Subject IDs
are sorted lexicographically and the same upstream modulo rule is applied: 48
train (d_s 1, d_t 3, d_v 44), 9 validation (d_r), 38 test. Roles are used exactly
as for BraTS2018; the test patients are evaluated once per run.

**Preprocessing.** `src/data/preprocess_brats_africa.py` calls the same
upstream functions in the same order as for BraTS2018 (crop to non-zero box,
crop/pad to 160 x 192 x 160, per-modality z-normalization over non-zero voxels,
160 axial slices of 4 channels). T1n, T1c, T2w, T2f are read in the order T1,
T1ce, T2, FLAIR. Every statistic is computed per patient, so nothing leaks from
the test patients, and the raw files are only read.

## Data dictionary (split files)

`splits/brats2018/deterministic_patient_manifest.csv` (BraTS2018)

| Column | Type | Meaning |
|---|---|---|
| `pat_id` | string | Internal ID used by the loader (`pat_<index>`) |
| `source_index` | int | Position after sorting by (grade, subject ID) |
| `subject_id` | string | Public BraTS2018 subject ID |
| `grade` | HGG / LGG | Tumor grade folder |
| `primary_split` | train / validation / test | Result of the modulo rule |
| `ralmis_role` | d_s / d_t / d_v / d_r / test | Role in the experiment |

`splits/brats_africa/patient_manifest.csv` (BraTS-Africa)

| Column | Type | Meaning |
|---|---|---|
| `index` | int | Position after sorting by subject ID |
| `subject_id` | string | Public BraTS-Africa subject ID (`BraTS-SSA-xxxxx-000`) |
| `pat_id` | string | Internal ID used by the loader |
| `primary_split` | train / validation / test | Result of the modulo rule |
| `role` | d_s / d_t / d_v / d_r / test | Role in the experiment |

`splits/brats_africa/split_summary.json` gives the role counts and the manifest
SHA-256; `brats_africa_pat_img_splits_DT3.npy` is the same split in the format the
upstream loader reads.

Per-round result files (`results/*/learning_curve*.csv`): one row per acquisition
round, with the labeled-region count, validation Dice and per-class Dice on d_r,
and the runtime of the round.
