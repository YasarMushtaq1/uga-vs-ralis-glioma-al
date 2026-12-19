#!/usr/bin/env python3
"""Rebuild the data-driven paper figures from the run outputs in results/.

    python src/figures/make_brats2018_figures.py            # writes into figures/regenerated/

Outputs
  gpu_usage.dat                      Fig. 4: 5-minute windows of the 5-s nvidia-smi log of
                                     R04 (hours, mean utilization %, peak memory GiB).
  validation_dice_uga_vs_ralis.png   Fig. 5: BraTS2018 validation Dice on d_r vs. acquired regions,
                                     R02 (UGA) and R04 (RALIS), initializer line (R01), no smoothing.
All other charts in the paper are drawn by pgfplots in paper/csci592_course/paper.tex from the
numbers in results/summary.json.
"""
import csv
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = ROOT / "figures" / "regenerated"
OUT.mkdir(parents=True, exist_ok=True)

# ---- Fig. 4: GPU usage, 5-minute windows (60 samples of 5 s)
rows = list(csv.DictReader((RES / "R04_brats2018_ralis_eval" / "gpu_monitor.csv").open()))
t0 = datetime.fromisoformat(rows[0]["timestamp"])
with (OUT / "gpu_usage.dat").open("w") as f:
    f.write("hours util mem\n")
    for i in range(0, len(rows), 60):
        w = rows[i:i + 60]
        hours = (datetime.fromisoformat(w[0]["timestamp"]) - t0).total_seconds() / 3600
        util = sum(float(r["utilization_percent"]) for r in w) / len(w)
        mem = max(int(r["memory_used_mib"]) for r in w) / 1024
        f.write(f"{hours:.3f} {util:.2f} {mem:.3f}\n")

# ---- Fig. 5: validation Dice curves
def curve(path, x="labeled_regions", y="validation_dice"):
    pts = [(int(r[x]), float(r[y])) for r in csv.DictReader(path.open()) if r[y]]
    return [p for p in pts if p[0] > 0]

uga = curve(RES / "R02_brats2018_uga" / "learning_curve.csv")
ral = curve(RES / "R04_brats2018_ralis_eval" / "learning_curve.csv")
summary = __import__("json").loads((RES / "summary.json").read_text())
init_val = summary["R01_brats2018_init"]["best_validation_dice"]
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, red = "#003366", "#c8102e"          # ugablue / ralisred of paper.tex
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=200)
    ax.plot(*zip(*ral), color=red, lw=0.8, label="RALIS (frozen policy)")
    ax.plot(*zip(*uga), color=blue, lw=1.1, label="UGA")
    ax.axhline(init_val, color="0.35", ls="--", lw=0.9, label=f"Supervised initializer ({init_val:.3f})")
    ax.axvline(1536, color="0.6", ls=":", lw=0.9)
    ax.text(1700, 0.06, "1,536 regions", fontsize=7, color="0.4")
    ax.set_xlim(0, 36000); ax.set_ylim(0, 0.9)
    ax.set_xlabel("Acquired regions"); ax.set_ylabel("Validation Dice ($d_r$)")
    ax.set_title("BraTS2018", fontsize=9)
    ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=7, loc="lower right")
    for side in ("top", "right"): ax.spines[side].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "validation_dice_uga_vs_ralis.png")
except ImportError:
    print("matplotlib not installed: skipped the PNG (gpu_usage.dat still written)")
print(f"UGA points {len(uga)}, RALIS points {len(ral)}; wrote {OUT}")
