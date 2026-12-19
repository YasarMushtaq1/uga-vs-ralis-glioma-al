#!/usr/bin/env python3
"""Extract genuine per-round UGA validation measurements from the native log."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/uga/run_01"
LOG = RUN / "log.txt"
TOTAL = 35_584
ROUNDS = 556
INCREMENT = 64

ROUND0 = {
    "validation_dice": 0.6029226898845917,
    "background_dice": 0.9956021274852642,
    "class1_dice": 0.0966982272555827,
    "class2_dice": 0.6525867786317338,
    "class3_dice": 0.6668036261657861,
}

FIELDS = [
    "round", "labeled_regions", "unlabeled_regions", "annotation_fraction",
    "validation_dice", "test_dice_if_repository_logged_it", "background_dice",
    "class1_dice", "class2_dice", "class3_dice",
    "patientwise_3d_dice_if_available", "WT_dice_if_available", "runtime",
]


def native_rows():
    lines = LOG.read_text().splitlines()[1:]
    if len(lines) < ROUNDS:
        raise RuntimeError(f"Expected at least {ROUNDS} native rows, found {len(lines)}")
    rows = []
    for round_number, line in enumerate(lines[:ROUNDS], 1):
        values = line.split()
        labeled = round_number * INCREMENT
        rows.append({
            "round": round_number,
            "labeled_regions": labeled,
            "unlabeled_regions": TOTAL - labeled,
            "annotation_fraction": labeled / TOTAL,
            "validation_dice": float(values[8]),
            "test_dice_if_repository_logged_it": "",
            "background_dice": float(values[9]),
            "class1_dice": float(values[10]),
            "class2_dice": float(values[11]),
            "class3_dice": float(values[12]),
            "patientwise_3d_dice_if_available": "",
            "WT_dice_if_available": "",
            "runtime": "",
        })
    return rows


def main():
    measured = native_rows()
    round0 = {
        "round": 0, "labeled_regions": 0, "unlabeled_regions": TOTAL,
        "annotation_fraction": 0.0,
        "test_dice_if_repository_logged_it": 0.61096,
        "patientwise_3d_dice_if_available": "", "WT_dice_if_available": "",
        "runtime": "", **ROUND0,
    }
    curve = [round0, *measured]
    with (RUN / "learning_curve.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(curve)

    targets = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.75, 1.00]
    low = [min(measured, key=lambda row: abs(row["annotation_fraction"] - target)) for target in targets]
    low_fields = [
        "target_fraction", "annotation_fraction", "labeled_regions", "validation_dice",
        "background_dice", "class1_dice", "class2_dice", "class3_dice", "round",
    ]
    with (RUN / "low_label_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=low_fields)
        writer.writeheader()
        for target, row in zip(targets, low):
            writer.writerow({"target_fraction": target, **{key: row[key] for key in low_fields[1:]}})

    aulc = sum(
        (right["annotation_fraction"] - left["annotation_fraction"])
        * (left["validation_dice"] + right["validation_dice"]) / 2
        for left, right in zip(curve, curve[1:])
    )
    thresholds = {}
    for threshold in (0.65, 0.70, 0.75, 0.80):
        hit = next((row for row in curve if row["validation_dice"] >= threshold), None)
        if hit:
            thresholds[str(threshold)] = {
                key: hit[key] for key in ("round", "labeled_regions", "annotation_fraction", "validation_dice")
            }
    best = max(measured, key=lambda row: row["validation_dice"])
    summary = {
        "curve_metric": "validation mean Dice",
        "curve_points_including_round_0": len(curve),
        "native_uga_evaluation_points": len(measured),
        "aulc_trapezoidal": aulc,
        "best_native_round": {key: best[key] for key in FIELDS if key in best},
        "first_threshold_crossings": thresholds,
        "note": "The repository did not evaluate the held-out test set per acquisition round.",
    }
    (RUN / "learning_curve_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
