# RALIS Evaluation Results — Run 01

## Frozen policy and evaluation

The evaluation used `results/ralis/agent_training/policy_last_jaccard_val.pth` (SHA-256 `962f7d3abc29777f93e4281959cfe5a69207c4beaef8a43814bb1e81a5af7911`), the final online policy saved at training episode 50. The upstream evaluation loader selects `policy_<snapshot>` with `snapshot=last_jaccard_val.pth`; it does not select an agent checkpoint based on the peak agent-training segmentation Dice.

Native evaluation called `select_action(..., test=True)`, which takes greedy online-policy argmax actions and bypasses epsilon exploration. No replay transitions, DQN optimizer updates, target-network updates, or policy backpropagation occurred. The segmentation model began fresh from the frozen repository-native supervised initializer and used SGD (lr 0.01, momentum 0.95, weight decay 0.0001), 49 epochs per acquisition interaction, then native final convergence with patience 40.

The native schedule was 556 interactions × 64 regions = 35,584 acquired regions. This differs from agent training (16 × 96); the exact 1,536-region comparison is interaction 24 against UGA round 24.

## Integrity

- Unique acquired regions: 35,584 / 35,584; duplicates: 0.
- Every recorded acquisition belonged to `d_v`; none belonged to `d_r` or the held-out test split.
- Full manifest SHA-256: `4618591f06e5a99a07bd5308a1e80f4d81eb308b67c563eb2f5750aec9c7fd5d`. The canonical `d_r`-row hash remains `7a75638d7f9f8fd5cc5be59c194df77e6a62fb50fade1d890ecf683825669f00`.
- The policy hash at completion matches the selected frozen policy hash.
- The one-time held-out test was executed only after final convergence stopped by native early stopping.

## Validation learning curve

Final acquisition-stage validation Dice was 0.692584. The best acquisition-stage validation Dice was 0.781960 at interaction 489. The complete raw interaction log is `results/ralis/evaluation/run_01/learning_curve_raw.csv`; the compact curve is `learning_curve.csv`.

| Regions | UGA Val Dice | RALIS Val Dice | Delta |
|---:|---:|---:|---:|
| 64 | 0.427512 | 0.247338 | -0.180174 |
| 128 | 0.524069 | 0.316105 | -0.207964 |
| 256 | 0.480467 | 0.322547 | -0.157921 |
| 512 | 0.550938 | 0.387213 | -0.163725 |
| 768 | 0.552966 | 0.336415 | -0.216551 |
| 1024 | 0.537952 | 0.377401 | -0.160551 |
| 1280 | 0.602867 | 0.345808 | -0.257060 |
| 1536 | 0.508927 | 0.376181 | -0.132746 |

At 1,536 regions, UGA = 0.508927; RALIS = 0.376181; absolute delta = -0.132746; relative delta = -26.08%. Matched-range AULC (0–1,536) was UGA 0.548788, RALIS 0.365858, delta -0.182930. UGA is the winner at the matched low-label budget.

## Native final held-out test

| Method | Budget | Native Final Test Dice |
|---|---:|---:|
| UGA | 35,584 regions | 0.799805 |
| RALIS | 35,584 regions | 0.755195 |

RALIS test Dice: overall 0.755195; background 0.996719; class 1 0.587141; class 2 0.680347; class 3 0.756574. Native `final_test()` selected the segmentation checkpoint using validation (`best_jaccard_val.pth`), never test performance.

## Runtime and limitations

GPU-monitor runtime was 24.39 hours and peak VRAM was 1997 MiB. This is one deterministic evaluation run; no additional seeds have been started. M-VAAL (300 2D slices, WT Dice 0.7025) remains contextual only because its acquisition unit and metric differ from regional RALIS/UGA.
