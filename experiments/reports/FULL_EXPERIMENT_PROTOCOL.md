# Frozen full-experiment protocol

The machine-readable authority is `configs/protocol.json`.
This is a deterministic protocol reproduction because upstream failed to save
the original `os.listdir()` patient-name mapping.

The experiment uses all four modalities in order T1, T1ce, T2, FLAIR and a 2D
FPN/ResNet-50 segmentation model. Acquisition labels one non-overlapping 40x48
region in an axial slice. UGA uses 20 MC-dropout passes, 64 regions per round,
and 35,584 regions total (556 rounds). RALIS agent training uses 50 episodes,
1,536 regions per episode, 16 regions per step, and 96 steps per episode. Its
reward is `100*(current d_r validation overlap - previous overlap)`, with zero
as the first-step reference. Evaluation resets all state and uses 64 regions
per round to the same 35,584-region budget.

Seeds follow repository roles for run 01: supervised initialization 234,
UGA/evaluation 20, and the RALIS agent seed referenced by the test script 55.

The held-out 114-patient test partition is evaluation-only. It cannot affect
training, reward, selection, checkpointing, compatibility choices, or method
selection. Smoke acquisitions and weights are excluded from all full runs.

## Required prerequisite

The repository scripts load a supervised DT3/ImageNet checkpoint that is not
distributed and is absent locally. It must first be trained from a clean state
using the upstream supervised recipe (maximum 1,500 epochs, patience 40) before
the UGA run can start. The smoke checkpoint is not eligible.
