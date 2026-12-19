#!/usr/bin/env bash
set -euo pipefail

ROOT="${UGA_ROOT:?set UGA_ROOT to the working directory (see README)}"
PY="${UGA_PYTHON:-python}"
CODE="$ROOT/third_party/ralmis_working"
DATA="$ROOT/data/processed/"
CKPT="$ROOT/results"
EXP="uga/run_01"
PRETRAIN_NAME="2021-11-03-supervised-brats18_DT3_stdAug_ImageNetBackbone_lr_0.01_234"
PRETRAIN_LOAD_EXP="pretraining/$PRETRAIN_NAME"

if [[ ! -f "$ROOT/results/pretraining/$PRETRAIN_NAME/best_jaccard_val.pth" ]]; then
  echo "Refusing to start: frozen best-validation initialization checkpoint is missing." >&2
  exit 2
fi

if [[ -f "$CKPT/$EXP/training_stage.pkl" && -f "$CKPT/$EXP/labeled_set_0.txt" ]]; then
  echo "Resuming the preserved run_01 UGA state."
elif [[ -f "$CKPT/$EXP/training_stage.pkl" || -f "$CKPT/$EXP/labeled_set_0.txt" ]]; then
  echo "Refusing to start: run_01 contains incomplete or inconsistent resume state." >&2
  exit 3
fi

if ! "$PY" -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() and torch.cuda.device_count() == 1 else 1)'; then
  echo "Refusing to start: exactly one CUDA GPU must be available." >&2
  exit 4
fi

mkdir -p "$CKPT/$EXP"
cd "$CODE"
# UGA is selected through upstream RALMIS option names: "--al-algorithm bald" and
# "--bald-iter" are required by the unmodified upstream run.py and must not be renamed.
exec "$PY" -u run.py \
  --exp-name "$EXP" --seed 20 --checkpointer \
  --ckpt-path "$CKPT" --data-path "$DATA" --code-path "$CODE" \
  --input-size 128 128 --only-last-labeled --dataset brats18 --modality 2D \
  --lr 0.01 --train-batch-size 8 --val-batch-size 2 \
  --patience 40 --region-size 40 48 --epoch-num 49 \
  --exp-name-toload "$PRETRAIN_LOAD_EXP" --load-weights \
  --budget-labels 35584 --num-each-iter 64 --al-algorithm bald \
  --rl-pool 100 --bald-iter 20 --train --test --final-test
