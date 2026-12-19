#!/usr/bin/env bash
set -euo pipefail
ROOT="${UGA_ROOT:?set UGA_ROOT to the working directory (see README)}"
PY="${UGA_PYTHON:-python}"
CODE="$ROOT/third_party/ralmis_working"
DATA="$ROOT/data/processed/"
CKPT="$ROOT/results/pretraining"
EXP="2021-11-03-supervised-brats18_DT3_stdAug_ImageNetBackbone_lr_0.01_234"
mkdir -p "$CKPT/$EXP"
cd "$CODE"
exec "$PY" -u train_supervised.py \
  --exp-name "$EXP" --checkpointer --ckpt-path "$CKPT" --data-path "$DATA" \
  --code-path "$CODE" --dataset brats18 --modality 2D --input-size 128 128 \
  --lr 0.01 --train-batch-size 8 --val-batch-size 2 --epoch-num 1500 \
  --patience 40 --test --final-test --snapshot best_jaccard_val.pth --seed 234
