# Compatibility changes

No upstream file is edited. Planned patches are restricted to:

1. deterministic paths/manifests and `.nii` filename support;
2. modern PyTorch API syntax (`softmax(..., dim=...)`, safe checkpoint load);
3. explicit CUDA/CPU device handling for smoke tests;
4. torchvision pretrained-weight API migration;
5. fixing execution defects without changing acquisition equations, model
   architecture, state/action/reward, split counts, budgets, or metrics.

Scientific deviations require a stop and review. The upstream duplicate
`scheduler.step()` in `run.py` is documented but will not silently be changed
for reproduction because it affects optimization.

## Applied in `third_party/ralmis_working`

- Corrected two deprecated `F.softmax(outputs)` calls to specify `dim=1`.
- Removed an unused import of `numpy.lib.type_check.imag`; that private module
  was removed in NumPy 2.x and the imported name is never referenced.
- Replaced `int(np.random.choice(..., 1))` with scalar indexing
  `int(np.random.choice(..., 1)[0])` in the 2D BraTS unlabeled-region sampler.
  NumPy 2.x rejects conversion of a one-dimensional one-element array; the
  sampled distribution and selected scalar are unchanged.
- Replaced exact tensor type comparisons with `isinstance(..., torch.Tensor)`
  in the medical transforms and BraTS 2D loader. Current MONAI returns a
  `MetaTensor` subclass from crop/pad; treating that tensor subclass as a tensor
  avoids an invalid NumPy `.copy()` call without changing transform values.
- Corrected selected-region mask indexing in the BraTS 2D active-learning
  loader. The mask retains shape `[1, H, W]`, while the upstream two-axis slice
  indexed the channel and height axes and revealed no labels for every native
  region whose first coordinate was greater than zero. Explicitly preserving
  the singleton channel axis restores the intended oracle reveal without
  changing acquisition, regions, labels, augmentation, or optimization.

## Real-data correction

An initial synthetic-shape assumption suggested changing the BraTS DQN feature
constant from 167 to 197. The real upstream state constructor disproved that
assumption: its reversed pooling-kernel ordering produces 54 values per entropy
summary, hence `5 + 3*54 = 167`; the pool is 231 after two 32-bin similarity
histograms. The experimental 197 change was reverted before any result or
training. The upstream scientific feature shape remains 167.
