#!/usr/bin/env python3
"""BraTS-Africa qualitative masks + per-patient test Dice and bootstrap intervals.

    cd mac_run && $UGA_PYTHON -I make_africa_masks.py

Uses the three saved BraTS-Africa models (R05 initializer, R06 UGA, R07 RALIS; the
best-validation checkpoints that the upstream final test evaluated) on the 38
held-out test patients. Writes
  results/africa/qualitative/africa_qualitative_masks.png   paper figure
  results/africa/qualitative/test_eval.json                 pooled + bootstrap Dice
  results/africa/qualitative/per_patient_dice.csv           per patient, per model

Slice selection is fixed in advance and uses only the ground truth: the sorted
test patients at four evenly spaced positions, each at its slice with the
largest tumor area. Model outputs play no part in the choice.
"""
import csv, glob, json, os, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "ralmis"))
os.chdir(HERE / "ralmis")
sys.argv = [sys.argv[0], "--dataset", "brats18", "--modality", "2D"]  # the upstream model reads these flags
import mps_shim  # noqa: F401,E402  (redirects .cuda() to MPS)
import torch  # noqa: E402
from models.fpn import FPN50  # noqa: E402
from models.fpn_bayesian import FPN50_bayesian  # noqa: E402

DATA = HERE / "data/BraTS_Africa/TrainingData"
RES = HERE / "results/africa_fair/seed1"   # fair rerun, seed 1
INIT1 = HERE / "results/africa/supervised_init"
OUT = HERE / "results/africa_fair/qualitative"; OUT.mkdir(parents=True, exist_ok=True)
DEV = mps_shim.DEV
C = 4
MODELS = {"Initializer": (FPN50, str(INIT1 / "best_jaccard_val.pth")),
          "RALIS": (FPN50, "ralis_1536/best_jaccard_val.pth"),
          "UGA": (FPN50_bayesian, "uga_1536/best_jaccard_val.pth")}
REPORTED = {k: [float(x) for x in (RES / d / "test_results.txt").read_text().splitlines()[1].strip(",").split(",")][2]
            for k, d in {"Initializer": str(INIT1), "RALIS": "ralis_1536", "UGA": "uga_1536"}.items()}

def load(cls, rel):
    net = cls(num_classes=C)
    sd = torch.load(RES / rel, map_location="cpu", weights_only=False)
    sd = sd.get("net", sd) if isinstance(sd, dict) and "net" in sd else sd
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    net.load_state_dict(sd)
    return net.to(DEV).eval()

nets = {k: load(*v) for k, v in MODELS.items()}

files = glob.glob(str(DATA / "volumes_2D/test/*.npy"))
pats = sorted({re.match(r"(pat_\d+)_slice", Path(f).name).group(1) for f in files}, key=lambda p: int(p[4:]))
manifest = {r["pat_id"]: r["subject_id"] for r in csv.DictReader(open(HERE / "data/BraTS_Africa/patient_manifest.csv"))}

def slices(p):
    n = len(glob.glob(str(DATA / f"volumes_2D/test/{p}_slice_*.npy")))
    return [(np.load(DATA / f"volumes_2D/test/{p}_slice_{z}.npy"), np.load(DATA / f"gts_2D/test/{p}_slice_{z}.npy")) for z in range(n)]

pos = np.round(np.linspace(0, len(pats) - 1, 4)).astype(int)
chosen = [pats[i] for i in pos]

cms = {k: {} for k in nets}           # per patient confusion matrices
keep = {}                              # selected slices for the figure
with torch.no_grad():
    for p in pats:
        sl = slices(p)
        imgs = np.stack([s[0] for s in sl]).astype(np.float32)          # Z,H,W,4
        gts = np.stack([s[1] for s in sl]).astype(np.int64)
        gts = np.where(gts == 4, 3, gts)
        x = torch.from_numpy(imgs).permute(0, 3, 1, 2)
        for k, net in nets.items():
            preds = []
            for b in range(0, len(x), 16):
                out, _ = net(x[b:b + 16].to(DEV))
                preds.append(out.argmax(1).cpu().numpy())
            pr = np.concatenate(preds)[:, :gts.shape[1], :gts.shape[2]]
            cms[k][p] = np.bincount(C * gts.ravel() + pr.ravel(), minlength=C * C).reshape(C, C)
            if p in chosen:
                z = int(np.argmax((gts > 0).sum(axis=(1, 2))))
                keep.setdefault(p, {"z": z, "img": imgs[z], "gt": gts[z]})[k] = pr[z]
        print(p, "done", flush=True)

def dice_from_cm(cm):
    tp = np.diag(cm).astype(float); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    d = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(C), where=(2 * tp + fp + fn) > 0)
    return d

def pooled(model, ids):
    return dice_from_cm(sum(cms[model][p] for p in ids))

res = {"test_patients": len(pats), "pooled": {}, "bootstrap_95ci": {}, "reported_mean_dice": REPORTED}
for k in nets:
    d = pooled(k, pats); res["pooled"][k] = {"mean": float(d.mean()), "per_class": [float(v) for v in d]}
rng = np.random.default_rng(592)
B = 2000
boot = {k: [] for k in list(nets) + ["UGA-RALIS", "UGA-Initializer"]}
for _ in range(B):
    ids = [pats[i] for i in rng.integers(0, len(pats), len(pats))]
    m = {k: pooled(k, ids).mean() for k in nets}
    for k in nets: boot[k].append(m[k])
    boot["UGA-RALIS"].append(m["UGA"] - m["RALIS"]); boot["UGA-Initializer"].append(m["UGA"] - m["Initializer"])
for k, v in boot.items():
    lo, hi = np.percentile(v, [2.5, 97.5]); res["bootstrap_95ci"][k] = [float(lo), float(hi)]
res["bootstrap"] = {"resamples": B, "unit": "patient", "seed": 592, "statistic": "pooled 4-class mean Dice"}
res["figure_patients"] = {p: {"subject_id": manifest[p], "slice": keep[p]["z"]} for p in chosen}
(OUT / "test_eval.json").write_text(json.dumps(res, indent=2) + "\n")

with (OUT / "per_patient_dice.csv").open("w", newline="") as f:
    w = csv.writer(f); w.writerow(["pat_id", "subject_id", "model", "bg", "class1", "class2", "class3", "mean"])
    for p in pats:
        for k in nets:
            d = dice_from_cm(cms[k][p]); w.writerow([p, manifest[p], k] + [f"{v:.4f}" for v in d] + [f"{d.mean():.4f}"])

# ---------------- figure
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
cols = ["#e8553d", "#3cb371", "#f2c12e"]          # class 1 red, 2 green, 3 yellow (as Fig. 8)
cmap = ListedColormap(["none"] + cols)
heads = ["FLAIR", "T1c", "Ground truth", "Initializer", "RALIS", "UGA"]
fig, axes = plt.subplots(len(chosen), 6, figsize=(10.5, 1.95 * len(chosen)), dpi=200)
for r, p in enumerate(chosen):
    k = keep[p]; flair = k["img"][..., 3]; t1c = k["img"][..., 1]
    panels = [(flair, None), (t1c, None), (flair, k["gt"]), (flair, k["Initializer"]), (flair, k["RALIS"]), (flair, k["UGA"])]
    for c, (bgimg, m) in enumerate(panels):
        ax = axes[r, c]; ax.imshow(np.rot90(bgimg), cmap="gray"); ax.set_xticks([]); ax.set_yticks([])
        if m is not None:
            mm = np.ma.masked_where(m == 0, m)
            ax.imshow(np.rot90(mm), cmap=cmap, vmin=0, vmax=3, alpha=0.75, interpolation="nearest")
        if r == 0: ax.set_title(heads[c], fontsize=9, fontweight="bold")
        if c == 0: ax.set_ylabel(f"{manifest[p]}\nslice {k['z']}", fontsize=6.5)
        for s in ax.spines.values(): s.set_visible(False)
fig.legend(handles=[Patch(color=cols[0], label="Class 1 (necrotic / non-enhancing core)"),
                    Patch(color=cols[1], label="Class 2 (edema)"), Patch(color=cols[2], label="Class 3 (enhancing tumor)")],
           loc="lower center", ncol=3, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(OUT / "africa_qualitative_masks.png")
print(json.dumps({k: res[k] for k in ("pooled", "bootstrap_95ci", "reported_mean_dice", "figure_patients")}, indent=1))
