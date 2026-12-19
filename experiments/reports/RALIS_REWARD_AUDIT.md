# RALIS reward audit

## Exact implementation

The BraTS agent-training path is in `run.py` lines 125–263. At the start of
every episode, `past_val_iu` is set to `0.0`; the code that would evaluate a
pre-action reference is commented out (lines 146–148). After acquisition,
`train_classif` trains the segmentation network and returns `vl_iu`. Reward is
then constructed at lines 204–206 as:

`r_t = 100 * (vl_iu_t - past_val_iu)`

The same scalar is repeated for all `num_each_iter` action groups. There is no
clipping or further normalization. `past_val_iu` becomes the current `vl_iu`,
so later rewards are immediate changes from the previous AL step. For the
first step of every episode the implemented baseline is zero—not a measured
pre-action score—despite the adjacent comment.

`vl_iu` is the validation mean IoU/Jaccard returned by `validate` through
`train_classif`, not patient-wise Dice and not held-out-test performance. The
28-patient primary validation partition (`d_r`, `pat_257`–`pat_284`) supplies
this labeled reward evaluation.

The repository BraTS training configuration uses 50 segmentation epochs per AL
step, learning rate 0.01, 16 queried regions per step, pool size 50, DQN batch
size 16, discount 0.999, DQN learning rate 0.001, and 9 DQN optimization epochs.

## Replay and target network

`ReplayMemory.push` emits one replay item per action group. With the repository
setting `num_each_iter=16`, one complete AL step emits 16 items. The Double-DQN
optimizer refuses to run when `len(memory) < BATCH_SIZE`; configured batch size
is 16. Online-policy argmax chooses the next action and the target network
provides its value. Loss is smooth L1 (Huber). No gradient clipping is present.
The target network is initialized by a hard copy and hard-copied every five
episodes; it is not soft-updated per optimizer step.

## Frozen-smoke blocker

The preserved smoke transition acquired exactly one real region, not the full
16-region action vector. Therefore it yields one genuine replay item and the
upstream optimizer must return without an update. Adding 15 acquisitions,
duplicating the transition, or reducing batch size would violate the frozen
continuation instructions. Reward evaluation and optimization were stopped
without fabricating data.
