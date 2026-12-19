# RALMIS/UGA acquisition-count semantics

The machine-readable frozen authority is `configs/protocol.json`.
The upstream BraTS UGA launcher passes `--num-each-iter 64 --rl-pool 100`.
In `run.py`, `num_groups = num_each_iter` and
`num_regions = num_each_iter * rl_pool`. Consequently each UGA round:

1. samples 6,400 currently unlabeled candidate regions;
2. reshapes them into 64 action groups of 100 regions each;
3. computes the native UGA statistic using 20 stochastic predictions;
4. selects the maximum-UGA region independently from each group.

Thus the exact mapping is:

| Quantity | UGA evaluation | RALIS agent training |
|---|---:|---:|
| `num_each_iter` | 64 | 16 |
| action groups per iteration | 64 | 16 |
| regions selected per action group | 1 | 1 |
| regions acquired per iteration | 64 | 16 |

There is no hidden four-region action. The earlier value 16 belongs to local
RALIS agent-training steps, not the frozen UGA evaluation. For UGA,
35,584 / 64 = 556 acquisition rounds exactly.

The acquisition unit is one non-overlapping 40 x 48 pixel region in one axial
slice. The acquisition population contains 139 `d_v` patients, 160 slices per
patient, and 16 regions per slice, totaling 355,840 available regions. The
35,584-region budget is 10% of that population; it is 100% of the frozen UGA
annotation budget, not 100% of all available `d_v` regions.
