# BraTS2018 dataset audit

Source archive: `data/raw/brats2018/brats2018-v10.zip` (outside this directory).
Raw data is not modified.

- 285 subjects: 210 HGG and 75 LGG
- 1,425 expected NIfTI files; every subject has T1, T1ce, T2, FLAIR, and SEG
- Archive filenames end in `.nii` (upstream loader hard-codes `.nii.gz`)
- The currently extracted directory contains HGG only; the archive contains the
  complete HGG+LGG cohort and is the authoritative local source.
- RALMIS modality order is T1, T1ce, T2, FLAIR.
- Upstream target volume is 160x192x160 at 1 mm isotropic spacing after
  nonzero-border cropping and centered crop/pad.
- Each modality is z-normalized independently over nonzero voxels; zero
  background remains zero.
- Labels are 0,1,2,4 in raw BraTS; the 2D loader maps label 4 to class 3.

## Split provenance

The original preprocessing enumerates `os.listdir()` without sorting, assigns
the primary split by enumeration index, then saves only `pat_N`. It does not
save the source-subject mapping. Consequently the exact historical subject
split cannot be recovered.

We use the prompt-authorized deterministic fallback: lexicographic sorting by
`(grade, subject_id)`, followed by the unchanged upstream modulo split and
unchanged DT3 numeric roles. This is **protocol reproduction, not exact split
reproduction**. Seed convention: 0 (no random draw).

Manifest: `manifests/deterministic_patient_manifest.csv`

SHA-256: `4618591f06e5a99a07bd5308a1e80f4d81eb308b67c563eb2f5750aec9c7fd5d`

Counts: primary train/test/validation = 143/114/28; within the 143 training
subjects, d_s/d_t/d_v = 1/3/139; d_r is the 28-subject validation/reward set.
