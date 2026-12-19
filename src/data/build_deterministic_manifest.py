#!/usr/bin/env python3
"""Build the documented deterministic fallback for RALMIS's lost BraTS mapping."""

import argparse
import csv
import hashlib
import json
import re
import zipfile
from pathlib import Path


PATTERN = re.compile(
    r"MICCAI_BraTS_2018_Data_Training/(HGG|LGG)/([^/]+)/"
    r"\2_(t1|t1ce|t2|flair|seg)\.nii$"
)
MODALITIES = ("t1", "t1ce", "t2", "flair", "seg")


def upstream_primary_split(source_index: int) -> str:
    if source_index % 2 == 0:
        return "train"
    if source_index % 5 == 0:
        return "validation"
    return "test"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()

    subjects: dict[tuple[str, str], set[str]] = {}
    with zipfile.ZipFile(args.archive) as archive:
        for name in archive.namelist():
            match = PATTERN.fullmatch(name)
            if match:
                grade, subject, modality = match.groups()
                subjects.setdefault((grade, subject), set()).add(modality)

    bad = {k: sorted(v) for k, v in subjects.items() if v != set(MODALITIES)}
    if bad:
        raise RuntimeError(f"Incomplete subjects: {bad}")
    if len(subjects) != 285:
        raise RuntimeError(f"Expected 285 subjects, found {len(subjects)}")

    # The upstream os.listdir order was not recorded. Sorting grade then subject is
    # the declared deterministic replacement. We preserve its modulo split rule
    # and its second-stage pat_N numbering (train, test, validation).
    ordered = sorted(subjects)
    groups: dict[str, list[tuple[int, str, str]]] = {
        "train": [], "test": [], "validation": []
    }
    for source_index, (grade, subject) in enumerate(ordered):
        groups[upstream_primary_split(source_index)].append(
            (source_index, grade, subject)
        )

    dt = {13, 40, 82}
    ds = {71}
    dr = set(range(257, 285))
    rows = []
    patient_index = 0
    for split in ("train", "test", "validation"):
        for source_index, grade, subject in groups[split]:
            if patient_index in dt:
                role = "d_t"
            elif patient_index in ds:
                role = "d_s"
            elif patient_index in dr:
                role = "d_r"
            elif split == "train":
                role = "d_v"
            else:
                role = split
            rows.append({
                "pat_id": f"pat_{patient_index}",
                "source_index": source_index,
                "subject_id": subject,
                "grade": grade,
                "primary_split": split,
                "ralmis_role": role,
            })
            patient_index += 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "deterministic_patient_manifest.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    metadata = {
        "status": "protocol reproduction, not exact split reproduction",
        "ordering": "lexicographic by (grade, BraTS subject ID)",
        "seed": 0,
        "seed_note": "No random draw; 0 is the recorded convention for deterministic sorting.",
        "manifest_sha256": digest,
        "counts": {
            "patients": len(rows),
            "HGG": sum(r["grade"] == "HGG" for r in rows),
            "LGG": sum(r["grade"] == "LGG" for r in rows),
            "train": sum(r["primary_split"] == "train" for r in rows),
            "test": sum(r["primary_split"] == "test" for r in rows),
            "validation": sum(r["primary_split"] == "validation" for r in rows),
            "d_s": sum(r["ralmis_role"] == "d_s" for r in rows),
            "d_t": sum(r["ralmis_role"] == "d_t" for r in rows),
            "d_v": sum(r["ralmis_role"] == "d_v" for r in rows),
            "d_r": sum(r["ralmis_role"] == "d_r" for r in rows),
        },
    }
    (args.output_dir / "deterministic_patient_manifest.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
