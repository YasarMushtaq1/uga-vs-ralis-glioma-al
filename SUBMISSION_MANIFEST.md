# Submission manifest

Package: CSCI-592 project, *UGA: Uncertainty-Guided Acquisition for Low-Label Glioma Segmentation*,
and its IEEE DG 2027 conference version.
Updated December 2026 with the fixed BraTS-Africa rerun (R11-R14), the initializer-loading patch and the updated conference paper; the per-folder counts below are from the original package. Every file's SHA-256 is in `CHECKSUMS.sha256` (verify with `shasum -a 256 -c CHECKSUMS.sha256`).

## Inventory

| Folder | Files | Size | Contents |
|---|---:|---:|---|
| `(root)/` | 3 | 49 KB | README, this manifest, CHECKSUMS.sha256 |
| `configs/` | 1 | 2 KB | Frozen experiment protocol (hyperparameters, budgets, seeds, stopping rules) |
| `configs/runs/` | 11 | 11 KB | Recorded arguments of R01-R10 (R06 and R09 reconstructed from their launchers); R04 evaluation protocol and policy selection |
| `data/` | 2 | 9 KB | Provenance, access, exclusions and data dictionary for both datasets; BraTS2018 dataset audit |
| `data/splits/brats2018/` | 2 | 14 KB | BraTS2018 patient split (subject IDs and roles; SHA-256 4618591f...) |
| `data/splits/brats_africa/` | 3 | 5 KB | BraTS-Africa patient split, role counts and loader split file (SHA-256 d1ea4d5a...) |
| `environment/` | 4 | 2 KB | Pinned requirements; RTX 5090 (BraTS2018) and Apple M1 Pro (BraTS-Africa) environments; upstream environment |
| `experiments/` | 1 | 3 KB | Run registry (R01-R10) |
| `experiments/R01_brats2018_init/` | 1 | 50 KB | Per-epoch training/validation log |
| `experiments/R02_brats2018_uga/` | 1 | 149 KB | Per-epoch log of all 556 rounds and final convergence |
| `experiments/R03_brats2018_ralis_agent/episode_logs/` | 50 | 1.2 MB | Logs of the 50 agent-training episodes |
| `experiments/R04_brats2018_ralis_eval/` | 1 | 149 KB | Per-epoch log of all 556 interactions and final convergence |
| `experiments/R05_africa_init/` | 1 | 23 KB | Per-epoch log of the BraTS-Africa initializer |
| `experiments/R06_africa_uga/` | 1 | 16 KB | Per-epoch log of the 24 UGA rounds |
| `experiments/R07_africa_ralis/` | 1 | 16 KB | Per-epoch log of the 24 frozen-RALIS rounds |
| `experiments/R08_africa_init_s2/` | 1 | 40 KB | Per-epoch log of the seed-2 BraTS-Africa initializer |
| `experiments/R09_africa_uga_s2/` | 1 | 16 KB | Per-epoch log of the 24 seed-2 UGA rounds |
| `experiments/R10_africa_ralis_s2/` | 1 | 16 KB | Per-epoch log of the 24 seed-2 frozen-RALIS rounds |
| `experiments/gpu_monitor/` | 1 | 201 KB | Apple M1 Pro GPU log of seed 2 (10-s samples: utilization, GPU memory, process RSS/CPU, phase) |
| `experiments/preflight_checks/` | 22 | 39 KB | Outputs of the pre-flight checks (preprocessing, state, reward, DQN, leakage) |
| `experiments/reports/` | 8 | 20 KB | Protocol, source, compatibility, reward and per-method result reports |
| `experiments/timelines/` | 2 | 1 KB | BraTS-Africa start/end times of every phase, seeds 1 and 2 |
| `figures/` | 4 | 1.6 MB | Figure assets used by both papers (Fig. 4 data, Fig. 5, Fig. 8, Fig. 12 of the course paper) |
| `paper/csci592_course/` | 3 | 2.3 MB | CSCI-592 course paper: LaTeX source, bibliography and compiled PDF (12 pages) |
| `paper/ieee_dg2027/` | 3 | 1.9 MB | IEEE DG 2027 conference paper: LaTeX source, bibliography and compiled PDF (6 pages) |
| `results/` | 3 | 20 KB | summary.json, paper_results_trace.csv (paper number -> run -> file), curve_variation.json |
| `results/R01_brats2018_init/` | 1 | 1 KB | Held-out test result |
| `results/R02_brats2018_uga/` | 8 | 490 KB | Completion record, test metrics, learning curve, low-label summary, leakage audit, acquisition history |
| `results/R03_brats2018_ralis_agent/` | 1 | 43 KB | DQN loss trace |
| `results/R03_brats2018_ralis_agent/acquisition_histories/` | 50 | 791 KB | Regions acquired in each of the 50 training episodes |
| `results/R04_brats2018_ralis_eval/` | 7 | 2.9 MB | Completion record, test metrics, learning curves, GPU monitor log, acquisition history |
| `results/R05_africa_init/` | 1 | 1 KB | Held-out test result |
| `results/R06_africa_uga/` | 3 | 88 KB | Test result, per-round learning curve, acquisition history |
| `results/R07_africa_ralis/` | 3 | 87 KB | Test result, per-round learning curve, acquisition history |
| `results/R08_africa_init_s2/` | 1 | 1 KB | Held-out test result |
| `results/R09_africa_uga_s2/` | 3 | 88 KB | Test result, per-round learning curve, acquisition history |
| `results/R10_africa_ralis_s2/` | 3 | 87 KB | Test result, per-round learning curve, acquisition history |
| `results/brats_africa_eval/seed1/` | 2 | 10 KB | Seed 1: per-patient test Dice (R05-R07), pooled Dice and bootstrap 95% CIs (used for Fig. 12) |
| `results/brats_africa_eval/two_seeds/` | 3 | 22 KB | Both seeds: per-patient test Dice, per-seed and two-seed paired bootstrap 95% CIs, M1 GPU summary per phase |
| `results/comparison/` | 2 | 2 KB | Per-round UGA vs RALIS validation Dice, 0-1,536 regions, both datasets |
| `src/analysis/` | 4 | 23 KB | Learning-curve extraction, RALIS finalization, curve-variation analysis, two-seed evaluation with bootstrap CIs |
| `src/checks/` | 6 | 25 KB | Pre-flight check scripts |
| `src/data/` | 3 | 10 KB | Split builder; preprocessing for BraTS2018 and BraTS-Africa |
| `src/figures/` | 2 | 10 KB | BraTS2018 figure script (Fig. 4 data, Fig. 5); BraTS-Africa masks and CIs (Fig. 12) |
| `src/launch/brats2018/` | 5 | 6 KB | Launchers for R01-R04 and the GPU monitor |
| `src/launch/brats_africa/` | 4 | 8 KB | Launchers for R05-R07 and seed 2 (R08-R10), and the no-sudo Apple GPU logger |
| `src/patches/` | 3 | 44 KB | Patches for upstream RALMIS a0b0659 (Python 3.12/PyTorch 2.7; Apple MPS) and the MPS shim |
| `src/upstream/` | 2 | 15 KB | Upstream repository URL, commit and tracked file list |

## Omitted or restricted items

| Item | Reason | How to obtain |
|---|---|---|
| BraTS2018 images and labels | Licensed; redistribution not permitted | Request from the BraTS organizers (`data/README.md`) |
| BraTS-Africa images and labels | Public (CC BY 4.0) but large; not student work | TCIA, doi:10.7937/v8h6-8x67 (`data/README.md`) |
| Preprocessed slices | Derived from the images | `src/data/preprocess_brats2018.py`, `src/data/preprocess_brats_africa.py` |
| Upstream RALMIS source code | Not student work; repository has no license file | Clone commit `a0b065989a57b6a973b4eaa37eb6c739e8eb3209`, apply `src/patches/` |
| Model and policy checkpoints (16 files, about 1.4 GB) | Size; not needed to audit the reported numbers | Kept by the author; SHA-256 below |
| Console streams, optimizer and restart states | Large and repetitive; the scientific logs are included | Kept by the author |

## Withheld checkpoints (SHA-256)

| Checkpoint | SHA-256 |
|---|---|
| R01 initializer, best validation | `384d332b0928ad5d315c69d790d8e751554365fc0f768896858c84413718da05` |
| R02 UGA, best validation | `440f7019019096785c85fa09fe6166e41a814fc256ca527e42f52974e002f4a8` |
| R02 UGA, final | `ec253e453c48a1f55c12c2b5703317a7a898cc23e22fd19e16bb5c50efa5c31e` |
| R03 RALIS online policy, episode 50 (also used by R07 and R10) | `962f7d3abc29777f93e4281959cfe5a69207c4beaef8a43814bb1e81a5af7911` |
| R04 RALIS evaluation, best validation | `b5ca1c89627c09378b2192175b4693fc2a1e98b862db4273b701454e2ced0625` |
| R04 RALIS evaluation, final | `0578f5eb2549ac6877869de67ac1c1d4791e33d5809ab755ca47f3a51fc1310f` |
| R05 BraTS-Africa initializer, best validation | `29d4efd588e7c17908250d3b493f11452a98bf43b41147a4eb78105859072c39` |
| R06 BraTS-Africa UGA, final | `e38e63d0b1ca2e7dca4332b137a4f8f3eb4ad235f64a394ff3c810f676f9c04d` |
| R07 BraTS-Africa RALIS, final | `32ca2e47243ca973e79f915ce8f794809a0881aac149731d4115a22089d6da79` |
| R06 BraTS-Africa UGA, best validation (used for test) | `6554810cff4aa7dde1c339e1db16d994497f8bcc90f90436210c8cb8f275a3f2` |
| R07 BraTS-Africa RALIS, best validation (used for test) | `a616dd10925846106576ef67091506ae78fedfea41d254597e9c560ea0f7500c` |
| R08 BraTS-Africa initializer seed 2, best validation | `97dd6e8a3b6e5ec3d0df984d1cc3ffadbc8dbf3926a4271ccf49663b3a245b57` |
| R09 BraTS-Africa UGA seed 2, best validation (used for test) | `9479496253186da91fdeb5a209d7696f76e355869a5dd75ca32d39b2de80ce47` |
| R09 BraTS-Africa UGA seed 2, final | `e9c18b65e46559c2d03619ffbb8d8ef242b36705a0f212027e6cd3e58a300245` |
| R10 BraTS-Africa RALIS seed 2, best validation (used for test) | `f6e5b0d58278b30e09e99cb156510280dd264d5d74be280af0bf793a4cee0379` |
| R10 BraTS-Africa RALIS seed 2, final | `51911c501758b64a827ae5225ffc874ea09885924775f00fa558bd423031c92a` |

## Code authorship

Everything in `src/` was written for this project: split builder, preprocessing
drivers, launchers, analysis and figure scripts, pre-flight checks, the patches
and the MPS shim. The method implementation is the upstream RALMIS code, which is
referenced, not bundled.

## Reproducing the main result

See `README.md`: section 1 audits every number without data or GPU, section 2
reruns BraTS2018 (R01-R04), section 3 reruns BraTS-Africa (R05-R10, two seeds).
