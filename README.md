# UGA: Uncertainty-Guided Acquisition for Low-Label Glioma Segmentation

Reproducibility package for the CSCI-592 project paper (`paper/csci592_course/paper.pdf`)
and its conference version for IEEE DG 2027 (`paper/ieee_dg2027/202464083.pdf`).

**Research question.** Can a simple uncertainty-based acquisition rule match or
beat a trained reinforcement-learning policy, at lower cost, for glioma
segmentation?

**Design.** UGA applies the existing BALD rule: it scores each candidate region by MC-dropout mutual
information (20 passes). RALIS (baseline) picks regions with a trained, then
frozen, deep Q-network. Data, patient split, segmenter, annotation unit and budget
are identical for both methods (see the correction below for what "identical" covers). BraTS2018 is the main
benchmark; BraTS-Africa is an external check.

## Important correction (initializer loading)

The upstream RALMIS code (`models/model_utils.py`, `load_models`) builds a new network
and loads the supervised initializer into that local variable, so the active-learning
network started from **random weights**, not from the initializer (0 of 190 tensors
matched). `src/patches/ralmis_fix_initializer_loading.patch` fixes this (192 of 192 match).

- **BraTS-Africa** was rerun with the fix (R11-R14). These are the results in the
  conference paper. The earlier BraTS-Africa runs (R06, R07, R09, R10) are kept but
  marked superseded.
- **BraTS2018** (R02, R04, and the RALIS agent R03) used the unfixed code and could not be
  rerun (the GPU and the dataset copy were no longer available). Both methods started from
  random weights there. This is not verified directly on BraTS2018; it follows from the
  shared code.
- `paper/csci592_course` reports the BraTS-Africa runs from before the fix. The conference
  paper `paper/ieee_dg2027` is the up-to-date one.
- On BraTS2018, UGA's test used its final model and RALIS's its validation-best model, so
  the two test scores are not compared; the methods are compared on best validation Dice.

## Main results

**BraTS2018** (one RTX 5090, one seed)

| Measure | RALIS | UGA | Runs |
|---|---|---|---|
| Validation Dice at 1,536 regions | 0.376 | **0.509** | R04, R02 |
| Matched AULC, 0–1,536 regions | 0.366 | **0.549** | R04, R02 |
| Test Dice at 35,584 regions (114 patients) | 0.755 | **0.800** | R04, R02 |
| Runtime (h) | 24.39 | **18.87** | R04, R02 |

**BraTS-Africa, fixed rerun** (1,536 regions, Apple M1 Pro, two seeds; both methods start from the
same trained initializer; RALIS uses the frozen BraTS2018 policy; validation-best checkpoints)

| Measure | Initializer | RALIS | UGA | Runs |
|---|---|---|---|---|
| Validation Dice at 1,536 regions, seed 1 / seed 2 | n/a | 0.478 / 0.471 | **0.640 / 0.674** | R12, R14, R11, R13 |
| AULC, 64-1,536 regions, seed 1 / seed 2 | n/a | 0.436 / 0.414 | **0.604 / 0.598** | same |
| Test Dice, seed 1 [95% CI] | 0.589 [0.526, 0.651] | 0.425 [0.395, 0.463] | **0.642** [0.600, 0.683] | R05, R12, R11 |
| Test Dice, seed 2 [95% CI] | 0.612 [0.548, 0.672] | 0.480 [0.443, 0.519] | **0.657** [0.625, 0.686] | R08, R14, R13 |
| Test Dice, mean of seeds [95% CI] | 0.600 [0.537, 0.661] | 0.453 [0.422, 0.486] | **0.650** [0.616, 0.682] | all |

CIs: 2,000 paired bootstrap resamples of the 38 test patients (patient variation only, not
training-run variation). UGA - RALIS = +0.218 [0.179, 0.252] (seed 1), +0.177 [0.125, 0.221]
(seed 2), +0.197 [0.161, 0.231] (mean). UGA - initializer = +0.053 [0.010, 0.104] (seed 1),
+0.046 [0.000, 0.096] (seed 2), +0.049 [0.007, 0.097] (mean). Details:
`results/brats_africa_eval/fair_rerun/seed_eval.json`.

The BraTS2018 numbers and the course paper are traced in
`results/paper_results_trace.csv`; the conference-paper BraTS-Africa numbers in
`results/paper_results_trace_dg2027_africa.csv`; all headline values are in `results/summary.json`.

## Runs

| ID | Dataset | What | Hardware |
|---|---|---|---|
| R01_brats2018_init | BraTS2018 | Supervised initializer | RTX 5090 |
| R02_brats2018_uga | BraTS2018 | UGA, 556 rounds × 64 regions | RTX 5090 |
| R03_brats2018_ralis_agent | BraTS2018 | RALIS agent training, 50 episodes | RTX 5090 |
| R04_brats2018_ralis_eval | BraTS2018 | Frozen RALIS, 556 rounds × 64 regions | RTX 5090 |
| R05_africa_init | BraTS-Africa | Supervised initializer | M1 Pro |
| R06_africa_uga | BraTS-Africa | UGA, 24 rounds × 64 regions (superseded) | M1 Pro |
| R07_africa_ralis | BraTS-Africa | Frozen R03 policy, 24 rounds × 64 regions (superseded) | M1 Pro |
| R08_africa_init_s2 | BraTS-Africa | Supervised initializer, seed 2 | M1 Pro |
| R09_africa_uga_s2 | BraTS-Africa | UGA, seed 2 (superseded) | M1 Pro |
| R10_africa_ralis_s2 | BraTS-Africa | Frozen R03 policy, seed 2 (superseded) | M1 Pro |
| R11_africa_fair_uga | BraTS-Africa | UGA, seed 1, initializer loading fixed | M1 Pro |
| R12_africa_fair_ralis | BraTS-Africa | Frozen R03 policy, seed 1, fixed | M1 Pro |
| R13_africa_fair_uga_s2 | BraTS-Africa | UGA, seed 2, fixed | M1 Pro |
| R14_africa_fair_ralis_s2 | BraTS-Africa | Frozen R03 policy, seed 2, fixed | M1 Pro |

The same ID names the config (`configs/runs/<ID>.json`), the logs
(`experiments/<ID>/`) and the outputs (`results/<ID>/`). `experiments/run_registry.csv`
lists timestamp, seed, status, key metrics and warnings for each run.

## Layout

```
README.md  SUBMISSION_MANIFEST.md  CHECKSUMS.sha256
paper/          csci592_course/ (course paper) and ieee_dg2027/ (6-page conference paper);
                each has .tex, references.bib and the PDF; figures are read from ../../figures
figures/        figure assets used by both papers
data/           README (provenance, access, exclusions, data dictionary), BraTS2018 audit,
                splits/brats2018/, splits/brats_africa/   (subject IDs and roles only, no images)
configs/        protocol.json (frozen protocol) and runs/<ID>.json (recorded arguments)
experiments/    run_registry.csv, <ID>/ training logs, preflight_checks/, reports/,
                timelines/ (BraTS-Africa start/end times), gpu_monitor/ (seed-2 M1 GPU log, 10-s samples)
results/        summary.json, paper_results_trace.csv, curve_variation.json,
                <ID>/ metrics and curves, comparison/,
                brats_africa_eval/seed1/ (Fig. 12 masks, seed-1 CIs), brats_africa_eval/two_seeds/ (both seeds, CIs, GPU summary)
src/data/       split builder and preprocessing (BraTS2018, BraTS-Africa)
src/launch/     brats2018/ and brats_africa/ launchers
src/analysis/   learning-curve extraction, RALIS finalization, curve variation, two-seed evaluation
src/figures/    figure scripts (BraTS2018 curves; BraTS-Africa masks + bootstrap CIs)
src/checks/     pre-flight checks run before the full experiments
src/patches/    patches for the upstream RALMIS code (Python 3.12/PyTorch 2.7; Apple MPS)
src/upstream/   upstream repository URL, commit and file list
environment/    requirements.txt; brats2018_rtx5090.md, brats_africa_m1pro.md, upstream_ralmis.md
```

## 1. Audit without data or GPU (minutes)

```bash
python src/analysis/curve_variation.py        # rewrites results/curve_variation.json
python src/figures/make_brats2018_figures.py  # writes figures/regenerated/ (needs matplotlib)
cd paper/csci592_course && pdflatex paper && bibtex paper && pdflatex paper && pdflatex paper && cd ../..
cd paper/ieee_dg2027 && pdflatex paper_dg2027 && bibtex paper_dg2027 && pdflatex paper_dg2027 && pdflatex paper_dg2027
```

`figures/regenerated/` must equal `figures/gpu_usage.dat` and
`figures/validation_dice_uga_vs_ralis.png` byte for byte. Compare
`results/summary.json` with Tables VI and IX of the course paper.

## 2. Full rerun on BraTS2018 (R01–R04, about 45 GPU-hours on an RTX 5090)

**Data.** BraTS2018 cannot be redistributed; request it as described in
`data/README.md`.

**Setup.** Python 3.12 with `environment/requirements.txt` plus OpenCV and SciPy.
The method code is the upstream RALMIS repository (no license file, so not bundled):

```bash
git clone https://github.com/carinaschmidt/ralmis work/third_party/ralmis_working
cd work/third_party/ralmis_working
git checkout a0b065989a57b6a973b4eaa37eb6c739e8eb3209
git apply ../../../src/patches/ralmis_modern_compatibility.patch
cd ../../..
mkdir -p work/scripts work/data/manifests
cp src/data/*.py src/analysis/*.py src/checks/*.py work/scripts/
cp data/splits/brats2018/deterministic_patient_manifest.csv work/data/manifests/
export UGA_ROOT="$PWD/work" UGA_PYTHON="$(which python)" UGA_BRATS_ZIP=/path/to/brats2018-v10.zip
```

The patch only adapts the code to Python 3.12, PyTorch 2.7 and NumPy 2; it changes
no acquisition rule, model or metric (`experiments/reports/COMPATIBILITY_CHANGES.md`).

| Step | Command | Run | Output |
|---|---|---|---|
| Split | `python work/scripts/build_deterministic_manifest.py "$UGA_BRATS_ZIP" work/data/manifests` | — | SHA-256 must be `4618591f…fd5d` |
| Preprocess | `python work/scripts/preprocess_brats2018.py` | — | 285 × 160 slices |
| Checks (optional) | scripts from `src/checks/` | — | as `experiments/preflight_checks/` |
| Initializer | `bash src/launch/brats2018/run_init.sh` | R01 | stops at epoch 200 |
| UGA | `bash src/launch/brats2018/run_uga.sh` | R02 | ~18.9 h |
| RALIS agent | `bash src/launch/brats2018/run_ralis_agent.sh` | R03 | policy, episode 50 |
| RALIS evaluation | `bash src/launch/brats2018/run_ralis_eval.sh` (+ `monitor_gpu.sh`) | R04 | ~24.4 h |
| Summaries | `python work/scripts/extract_uga_learning_curve.py`; `python work/scripts/finalize_ralis_evaluation.py` | R02, R04 | curves, `COMPLETE.json` |

UGA and the RALIS agent are independent; the RALIS evaluation needs the R03
policy. Each launcher refuses to start unless exactly one CUDA GPU is visible.
The test set is evaluated once per method, at the end.

## 3. Rerun on BraTS-Africa (R05–R10, about 9 h per seed on an Apple M1 Pro)

1. Download BraTS-Africa from TCIA (doi:10.7937/v8h6-8x67, CC BY 4.0); keep `95_Glioma`.
2. Clone RALMIS at the same commit into `<mac_root>/ralmis`, apply
   `src/patches/ralmis_mac_mps.patch`, copy `src/patches/mps_shim.py` next to
   `run.py`, and copy `src/launch/brats_africa/*.sh`, `src/data/preprocess_brats_africa.py`
   and `src/figures/make_africa_masks_and_ci.py` into `<mac_root>/`.
3. `python preprocess_brats_africa.py /path/to/95_Glioma <mac_root>/processed/BraTS2018`;
   copy the written `brats_africa_pat_img_splits_DT3.npy` over
   `ralmis/data/brats18_pat_img_splits_DT3.npy`. Manifest SHA-256: `d1ea4d5a…fe30`.
4. `export UGA_PYTHON=$(which python)`; `caffeinate -i -s ./run_init_and_uga.sh` (R05, R06).
5. Copy the R03 policy to `results/africa/ralis_policy_brats18/policy_last_jaccard_val.pth`
   (SHA-256 `962f7d3a…7911`), link `results/africa/supervised_init_brats18fmt -> supervised_init`
   (the loader needs "brats18" in the name), then `caffeinate -i -s ./run_ralis.sh` (R07).
6. `python -I make_africa_masks_and_ci.py` rebuilds Fig. 12, the per-patient Dice and
   the bootstrap CIs, and checks that the pooled Dice equals the reported test Dice.
7. Seed 2 (R08–R10): `caffeinate -i -s ./run_seed2.sh` runs the initializer, UGA and
   RALIS with seeds 592 and logs the GPU every 10 s (`monitor_gpu_mac.sh`, no sudo).
8. `python -I eval_africa_seeds.py` evaluates all six models and writes the per-seed and
   two-seed bootstrap CIs and the per-phase GPU summary (`results/brats_africa_eval/two_seeds/`).

Note: upstream `--train` is `store_false`; passing it *disables* DQN updates,
which is what a frozen-policy evaluation needs.

## 3b. Fixed BraTS-Africa rerun (R11-R14, about 2 h per run on an Apple M1 Pro)

Apply `src/patches/ralmis_fix_initializer_loading.patch` on top of the patched upstream code
(copy it to `<mac_root>/ralmis_fair`), keep the R05/R08 initializers, then run
`src/launch/brats_africa_fair/run_fair.sh` (seeds 1 and 2, UGA and RALIS; resumable via DONE
markers; `run_fair_s2uga.sh` runs seed-2 UGA in a second process). Then
`python -I src/analysis/eval_africa_fair.py` (test re-evaluation and bootstrap CIs) and
`python -I src/figures/make_africa_masks_fair.py` (Fig. 4b masks).

## Expected outputs

Up to GPU nondeterminism:

- R01: best validation Dice 0.6029 (epoch 159), test 0.6110.
- R02: validation 0.5089 at 1,536 regions; matched AULC 0.5488; best 0.8130 (round 467); test 0.7998.
- R04: validation 0.3762 at 1,536 regions; matched AULC 0.3659; best 0.7820 (interaction 489); test 0.7552.
- R02/R04: 35,584 regions, zero duplicates, zero split leakage.
- R11-R14 (fixed, used in the conference paper): test 0.6425 (UGA s1), 0.4248 (RALIS s1), 0.6571 (UGA s2), 0.4803 (RALIS s2).
- Superseded runs, before the fix: R05: best validation 0.6498 (epoch 50), test 0.5892. R06: validation 0.6648, test 0.5837. R07: validation 0.4511, test 0.4665.
- R08: best validation 0.7026 (epoch 118), test 0.6116. R09: validation 0.6915, test 0.6402. R10: validation 0.3931, test 0.4973.

## Known limitations

- BraTS2018 was run with the initializer-loading bug and not rerun (see the correction above).
- RALIS on BraTS-Africa is a policy transferred from BraTS2018, not trained on BraTS-Africa.
- The BraTS-Africa fixed runs partly overlapped on one laptop (R12 with R13, R14 with R13), so their wall-clock times are not a clean comparison.
- BraTS2018: one seed per method. BraTS-Africa: two seeds (a range, not an interval across seeds).
- Confidence intervals only for BraTS-Africa (BraTS2018 per-patient scores were not saved).
- The BraTS2018 split was rebuilt deterministically; the original mapping was not saved upstream.
- RALIS uses our own agent (no public pretrained agent existed).
- Region count approximates labeling effort; clinician time was not measured.
- R02's test used the final in-memory model, not the reloaded validation-best checkpoint.
- Score is four-class mean Dice from 2-D evaluation, not patient-wise 3-D BraTS sub-region Dice.
- BraTS-Africa: only the 1,536-region budget, 38 test patients, different hardware; the laptop slept
  during R09, so its wall clock (13.4 h) is replaced by awake time from the GPU log (3.5 h).
- The BraTS2018 mask figure (Fig. 8) is a figure asset; its script is not included.

## Naming note

The upstream code exposes UGA's mutual-information rule as `--al-algorithm bald
--bald-iter 20`; the launchers and recorded arguments keep these names so they run
against the unmodified upstream commit.
