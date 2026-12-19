# UGA run 01 results

## Protocol and dataset

This run uses the frozen deterministic BraTS2018 split with 143 primary-train
patients, including 3 supervised-initialization patients and 139 disjoint UGA
acquisition/evaluation patients, plus 28 validation/reward patients and 114
held-out test patients. The manifest SHA-256 is
`4618591f06e5a99a07bd5308a1e80f4d81eb308b67c563eb2f5750aec9c7fd5d`.

The initializer was selected solely by validation performance: epoch 159,
validation mean Dice 0.6029227. Its held-out test mean Dice was 0.61096.

UGA is predictive entropy minus expected entropy over 20 stochastic dropout
predictions. Each acquisition unit is one non-overlapping 40 x 48 region in a
single axial slice. Every round scores a repository-sampled pool of 6,400
regions arranged as 64 groups of 100 and selects one maximum-UGA region per
group. This produces 64 regions per round. The completed acquisition comprises
556 rounds and 35,584 unique regions, with zero duplicates.

## Learning curve and label efficiency

The repository measured validation performance after every acquisition round;
it did not evaluate the held-out test set at intermediate rounds. The complete
native curve is preserved in `results/uga/run_01/learning_curve.csv`.

| Target budget | Actual fraction | Regions | Round | Validation Dice |
|---:|---:|---:|---:|---:|
| 5% | 5.036% | 1,792 | 28 | 0.60300 |
| 10% | 10.072% | 3,584 | 56 | 0.63161 |
| 20% | 19.964% | 7,104 | 111 | 0.67878 |
| 30% | 30.036% | 10,688 | 167 | 0.71677 |
| 40% | 39.928% | 14,208 | 222 | 0.77197 |
| 50% | 50.000% | 17,792 | 278 | 0.76893 |
| 75% | 75.000% | 26,688 | 417 | 0.80357 |
| 100% | 100.000% | 35,584 | 556 | 0.80575 |

Trapezoidal validation AULC, using acquisition-budget fraction on the x-axis,
is **0.7445922**. The first measured threshold crossings were:

- Dice 0.65: round 39, 2,496 regions (7.014%).
- Dice 0.70: round 108, 6,912 regions (19.424%).
- Dice 0.75: round 162, 10,368 regions (29.137%).
- Dice 0.80: round 294, 18,816 regions (52.878%).

The best acquisition-round validation Dice was 0.8129899 at round 467 (29,888
regions; 83.993% of the annotation budget). Final convergence and held-out test
results will be frozen below after the existing process exits naturally.

## Final convergence and held-out test

Final convergence executed through epoch 40 and stopped naturally because the
validation metric did not exceed the existing best within patience 40. Epoch
39 is the last logged convergence row; epoch 40 triggered the stop before the
logger append. The validation-selected checkpoint remains the acquisition-run
checkpoint from round 467, local epoch 48, with validation Dice 0.8129899.

The repository then evaluated the held-out test exactly once. Its native
`final_test()` call uses the in-memory final-convergence model and does not
reload `best_jaccard_val.pth`; therefore these test values correspond to the
epoch-40 in-memory model, while the separately preserved validation-selected
checkpoint remains round 467 / local epoch 48. No second test was run to avoid
violating the frozen one-test policy.

| Metric | Result |
|---|---:|
| Mean Dice | **0.799805** |
| Background Dice | 0.997829 |
| Class 1 Dice | 0.657248 |
| Class 2 Dice | 0.753191 |
| Class 3 Dice | 0.790953 |

Patient-wise 3D Dice and WT Dice were not separately emitted by this frozen 2D
evaluation, so they are left unreported rather than inferred.

Relative to the initial supervised test Dice of 0.61096, UGA improved by
**0.188845 Dice**, or **30.91% relative**. Foreground-class absolute gains were
0.481892, 0.134227, and 0.137287 for classes 1, 2, and 3 respectively.

| Stage | Labeled UGA budget | Validation Dice | Test Dice |
|---|---:|---:|---:|
| Initial supervised | 0 | 0.602923 | 0.610960 |
| UGA 10% | 3,584 | 0.631607 | not evaluated |
| UGA 20% | 7,104 | 0.678778 | not evaluated |
| UGA 30% | 10,688 | 0.716767 | not evaluated |
| UGA 50% | 17,792 | 0.768930 | not evaluated |
| UGA 75% | 26,688 | 0.803572 | not evaluated |
| UGA 100% | 35,584 | 0.805748 | 0.799805 after final convergence |

Artifact timestamps give an approximate end-to-end runtime of 18 hours 52
minutes. Peak VRAM was not continuously logged; spot checks during execution
cannot support a defensible peak value.

## Integrity and limitations

- Duplicate acquisitions: zero.
- Acquisition/validation/test patient partitions are disjoint by the frozen
  manifest; the held-out test did not affect acquisition or checkpointing.
- Intermediate values are validation Dice, not test Dice. No unmeasured test
  values were invented or interpolated.
- The M-VAAL reference uses labeled 2D slices and WT Dice, whereas this run uses
  40 x 48 regions and four-class mean Dice; direct superiority claims would be
  invalid without protocol qualification.
- The final 100%-budget result represents convergence on the fully exhausted
  **frozen annotation budget** and should be interpreted as an upper endpoint
  rather than the principal low-label result. It covers 10% of the full native
  `d_v` region population, because the frozen budget itself is 35,584 of
  355,840 available regions.
