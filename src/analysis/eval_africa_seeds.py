#!/usr/bin/env python3
"""BraTS-Africa test evaluation over both seeds, with patient-bootstrap 95% CIs.

    cd mac_run && $UGA_PYTHON -I eval_africa_seeds.py

For each seed (1 = results/africa, 2 = results/africa_seed2) the three best-validation
checkpoints (initializer, RALIS, UGA) are run on the 38 test patients; a confusion
matrix is kept per patient. Then, with 2000 patient resamples (seed 592), the SAME
resampled patients are used for every model and both seeds (paired bootstrap):
  per seed   : pooled 4-class mean Dice of each model, UGA-RALIS, UGA-Initializer
  two seeds  : mean over the two seeds of the same quantities
The bootstrap covers test-patient sampling only; with two seeds the seed-to-seed
spread is reported separately as a range (no interval is claimed from n=2 seeds).
Also summarises logs/seed2/gpu_usage.csv per phase.
Writes results/africa_seeds/{seed_eval.json, per_patient_dice.csv, gpu_summary.json}.
"""
import csv, glob, json, os, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "ralmis")); os.chdir(HERE / "ralmis")
sys.argv = [sys.argv[0], "--dataset", "brats18", "--modality", "2D"]  # upstream model reads these flags
import mps_shim  # noqa: E402,F401
import torch  # noqa: E402
from models.fpn import FPN50  # noqa: E402
from models.fpn_bayesian import FPN50_bayesian  # noqa: E402

DATA = HERE / "data/BraTS_Africa/TrainingData"
SEEDS = {1: HERE / "results/africa", 2: HERE / "results/africa_seed2"}
OUT = HERE / "results/africa_seeds"; OUT.mkdir(parents=True, exist_ok=True)
DEV, C, B = mps_shim.DEV, 4, 2000
MODELS = {"Initializer": (FPN50, "supervised_init"), "RALIS": (FPN50, "ralis_1536"), "UGA": (FPN50_bayesian, "uga_1536")}

def load(cls, path):
    net = cls(num_classes=C)
    sd = torch.load(path, map_location="cpu", weights_only=False)
    sd = sd["net"] if isinstance(sd, dict) and "net" in sd else sd
    net.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in sd.items()})
    return net.to(DEV).eval()

def reported(d):
    return [float(x) for x in (d / "test_results.txt").read_text().splitlines()[1].strip(",").split(",")][2]

def dice(cm):
    tp = np.diag(cm).astype(float); den = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return np.divide(2 * tp, den, out=np.zeros(C), where=den > 0)

files = glob.glob(str(DATA / "volumes_2D/test/*.npy"))
pats = sorted({re.match(r"(pat_\d+)_slice", Path(f).name).group(1) for f in files}, key=lambda p: int(p[4:]))
manifest = {r["pat_id"]: r["subject_id"] for r in csv.DictReader(open(HERE / "data/BraTS_Africa/patient_manifest.csv"))}
vol = {}
for p in pats:
    n = len(glob.glob(str(DATA / f"volumes_2D/test/{p}_slice_*.npy")))
    x = np.stack([np.load(DATA / f"volumes_2D/test/{p}_slice_{z}.npy") for z in range(n)]).astype(np.float32)
    g = np.stack([np.load(DATA / f"gts_2D/test/{p}_slice_{z}.npy") for z in range(n)]).astype(np.int64)
    vol[p] = (torch.from_numpy(x).permute(0, 3, 1, 2), np.where(g == 4, 3, g))

cms, rep = {}, {}
with torch.no_grad():
    for s, root in SEEDS.items():
        for m, (cls, d) in MODELS.items():
            net = load(cls, root / d / "best_jaccard_val.pth"); rep[(s, m)] = reported(root / d)
            for p in pats:
                x, g = vol[p]
                pr = np.concatenate([net(x[b:b + 16].to(DEV))[0].argmax(1).cpu().numpy() for b in range(0, len(x), 16)])
                pr = pr[:, :g.shape[1], :g.shape[2]]
                cms[(s, m, p)] = np.bincount(C * g.ravel() + pr.ravel(), minlength=C * C).reshape(C, C)
            print(f"seed {s} {m} done", flush=True)
            del net

def stats(ids):
    """pooled mean Dice per (seed, model) on patient list ids, plus derived quantities"""
    v = {(s, m): dice(sum(cms[(s, m, p)] for p in ids)).mean() for s in SEEDS for m in MODELS}
    out = {}
    for s in SEEDS:
        for m in MODELS: out[f"seed{s}/{m}"] = v[(s, m)]
        out[f"seed{s}/UGA-RALIS"] = v[(s, "UGA")] - v[(s, "RALIS")]
        out[f"seed{s}/UGA-Initializer"] = v[(s, "UGA")] - v[(s, "Initializer")]
    for k in ["Initializer", "RALIS", "UGA", "UGA-RALIS", "UGA-Initializer"]:
        out[f"mean/{k}"] = np.mean([out[f"seed{s}/{k}"] for s in SEEDS])
    return out

point = stats(pats)
rng = np.random.default_rng(592)
boot = {k: [] for k in point}
for _ in range(B):
    ids = [pats[i] for i in rng.integers(0, len(pats), len(pats))]
    for k, v in stats(ids).items(): boot[k].append(v)
res = {"test_patients": len(pats),
       "bootstrap": {"resamples": B, "unit": "patient", "seed": 592, "paired": "same resample for all models and seeds",
                     "statistic": "pooled 4-class mean Dice (incl. background)"},
       "estimates": {k: {"point": float(point[k]), "ci95": [float(x) for x in np.percentile(boot[k], [2.5, 97.5])],
                         "p_boot_le_0": float(np.mean(np.array(boot[k]) <= 0)) if "-" in k else None} for k in point},
       "seed_range": {k: [float(min(point[f"seed{s}/{k}"] for s in SEEDS)), float(max(point[f"seed{s}/{k}"] for s in SEEDS))]
                      for k in ["Initializer", "RALIS", "UGA", "UGA-RALIS", "UGA-Initializer"]},
       "per_class": {f"seed{s}/{m}": [float(x) for x in dice(sum(cms[(s, m, p)] for p in pats))] for s in SEEDS for m in MODELS},
       "reported_by_upstream_final_test": {f"seed{s}/{m}": rep[(s, m)] for s in SEEDS for m in MODELS}}
(OUT / "seed_eval.json").write_text(json.dumps(res, indent=1) + "\n")

with (OUT / "per_patient_dice.csv").open("w", newline="") as f:
    w = csv.writer(f); w.writerow(["seed", "pat_id", "subject_id", "model", "bg", "class1", "class2", "class3", "mean"])
    for s in SEEDS:
        for p in pats:
            for m in MODELS:
                d = dice(cms[(s, m, p)]); w.writerow([s, p, manifest[p], m] + [f"{x:.4f}" for x in d] + [f"{d.mean():.4f}"])

# GPU usage summary (seed-2 run)
gpu = list(csv.DictReader(open(HERE / "logs/seed2/gpu_usage.csv")))
summ = {}
for ph in dict.fromkeys(r["phase"] for r in gpu):
    rows = [r for r in gpu if r["phase"] == ph and r["device_util_pct"]]
    if not rows: continue
    col = lambda c: np.array([float(r[c]) for r in rows])
    summ[ph] = {"samples": len(rows), "minutes": round(len(rows) * 10 / 60, 1),
                "device_util_pct_mean": round(col("device_util_pct").mean(), 1),
                "device_util_pct_p95": round(float(np.percentile(col("device_util_pct"), 95)), 1),
                "gpu_inuse_mem_mib_mean": round(col("gpu_inuse_mem_mib").mean()), "gpu_inuse_mem_mib_max": int(col("gpu_inuse_mem_mib").max()),
                "proc_rss_mib_max": int(col("proc_rss_mib").max()), "proc_cpu_pct_mean": round(col("proc_cpu_pct").mean(), 1)}
(OUT / "gpu_summary.json").write_text(json.dumps(summ, indent=1) + "\n")
print(json.dumps({k: v for k, v in res["estimates"].items()}, indent=1)); print(json.dumps(summ, indent=1))
