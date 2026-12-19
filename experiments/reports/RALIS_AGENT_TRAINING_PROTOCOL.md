# Local RALIS agent-training protocol

This stage is isolated from the completed UGA run. It uses the unchanged
deterministic patient manifest and the repository-native BraTS RALIS training
loop with seed 55. UGA weights, masks, actions, optimizer state, and acquisition
history are not loaded.

## Interaction protocol

- 50 episodes.
- Fresh segmentation model, optimizer, annotation masks, and acquisition
  history at each episode; the online/target DQN and genuine replay persist
  across episodes as upstream specifies.
- 1,536 acquired regions per episode, 16 per interaction: 96 interactions per
  episode and 4,800 total interactions.
- Candidate state shape expected from the verified real-data path:
  `[16, 50, 231]`.
- Each segmentation update executes 50 epochs. With 16 newly selected regions
  and batch size 32, this is 50 native optimizer steps per interaction.
- Reward is exactly `100 * (vl_iu_current - past_val_iu)` on `d_r`; the first
  `past_val_iu` of every episode is zero because upstream's pre-action
  evaluation is commented out.

## DQN

The online and target models are identical `QueryNetworkDQN` networks with
Conv1d branches for the candidate and fixed-state representations. The DQN
optimizer is SGD with learning rate 0.001, momentum 0.95, and weight decay
0.001. Gamma is 0.999 and the loss is smooth L1 (Huber); upstream applies no
DQN gradient clipping.

Exploration uses
`epsilon = 0.05 + (0.9 - 0.05) * exp(-steps_done / 10)`. Replay capacity is
600 genuine per-group transitions and batch size is 16. A 16-region action
pushes 16 transitions, so the native replay warm-up condition is satisfied at
the first interaction. The parsed `--dqn-epochs 9` argument is not forwarded
by `run.py`; the effective `optimize_model_conv` default is one epoch per call.
This upstream-effective behavior is preserved rather than silently corrected.

The target DQN receives a periodic hard copy every five interactions within an
episode, including counter zero. The online policy and optimizer are saved
after every interaction; the target is saved at every synchronization. The
repository selects `policy_best_jaccard_val.pth` using the best episode-end
`d_r` validation metric, never held-out test performance.

## Safety and recovery

The held-out test partition is not opened during agent training. Smoke-test
transitions and UGA state are excluded. Native upstream checkpoints do not
serialize replay memory, epsilon/step state, or complete mid-episode RNG state;
therefore a process crash cannot be claimed bit-exact resumable. If such a
crash occurs, training must stop for review rather than merge a reconstructed
trajectory. This limitation is documented rather than changing the scientific
loop before launch.
