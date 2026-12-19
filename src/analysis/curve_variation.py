#!/usr/bin/env python3
"""Round-to-round variation of the validation curves and initializer crossings.

    python src/analysis/curve_variation.py      # writes results/curve_variation.json

Used in the paper's Analysis Protocol, Results and Discussion (BraTS2018 runs R02/R04,
BraTS-Africa runs R06/R07). No GPU or data needed.
"""
import csv, json, statistics as st
from pathlib import Path

RES = Path(__file__).resolve().parents[2] / "results"
S = json.loads((RES / "summary.json").read_text())
RUNS = {
    "brats2018_uga": ("R02_brats2018_uga/learning_curve.csv", "labeled_regions", S["R01_brats2018_init"]["best_validation_dice"]),
    "brats2018_ralis": ("R04_brats2018_ralis_eval/learning_curve.csv", "labeled_regions", S["R01_brats2018_init"]["best_validation_dice"]),
    "africa_uga": ("R06_africa_uga/learning_curve_raw.csv", "labeled_regions_after", S["brats_africa"]["R05_africa_init"]["best_validation_dice"]),
    "africa_ralis": ("R07_africa_ralis/learning_curve_raw.csv", "labeled_regions_after", S["brats_africa"]["R05_africa_init"]["best_validation_dice"]),
}

def stats(ys):
    d = [abs(ys[i + 1] - ys[i]) for i in range(len(ys) - 1)]
    return {"points": len(ys), "mean_abs_round_change": round(st.mean(d), 4), "max_abs_round_change": round(max(d), 4),
            "drops_over_0.05": sum(1 for i in range(len(ys) - 1) if ys[i + 1] - ys[i] < -0.05)}

out = {}
for name, (f, x, init) in RUNS.items():
    c = [(int(r[x]), float(r["validation_dice"])) for r in csv.DictReader((RES / f).open()) if r["validation_dice"]]
    c = [p for p in c if p[0] > 0]
    below = [b for b, y in c if y < init]
    out[name] = {"initializer_validation_dice": round(init, 4),
                 "low_label_64_1536": stats([y for b, y in c if b <= 1536]),
                 "full_range": stats([y for _, y in c]),
                 "first_regions_at_or_above_initializer": next((b for b, y in c if y >= init), None),
                 "last_regions_below_initializer": max(below) if below else None}
(RES / "curve_variation.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=1))
