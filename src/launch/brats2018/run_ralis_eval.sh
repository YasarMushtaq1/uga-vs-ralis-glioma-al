#!/usr/bin/env bash
set -euo pipefail

ROOT="${UGA_ROOT:?set UGA_ROOT to the working directory (see README)}"
PY="${UGA_PYTHON:-python}"
CODE="$ROOT/third_party/ralmis_working"
DATA="$ROOT/data/processed/"
CKPT="$ROOT/results"
EXP="ralis/evaluation/run_01"
AGENT="ralis/agent_training"
PRETRAIN="pretraining/2021-11-03-supervised-brats18_DT3_stdAug_ImageNetBackbone_lr_0.01_234"

test -f "$ROOT/results/$AGENT/ralis_episode_restart.pt"
test -f "$ROOT/results/$AGENT/policy_last_jaccard_val.pth"
test -f "$ROOT/results/$PRETRAIN/best_jaccard_val.pth"

if [[ -f "$ROOT/results/$EXP/COMPLETE.json" ]]; then
  echo "Refusing to rerun completed RALIS evaluation run_01." >&2
  exit 2
fi
if ! "$PY" -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() and torch.cuda.device_count() == 1 else 1)'; then
  echo "Refusing to start: exactly one CUDA GPU must be available." >&2
  exit 3
fi

mkdir -p "$ROOT/results/$EXP"
exec > >(tee -a "$ROOT/results/$EXP/console.log") 2>&1
cd "$CODE"
exec "$PY" -u run.py --full-res --exp-name "$EXP" \
  --seed 20 --checkpointer --ckpt-path "$CKPT" --data-path "$DATA" --code-path "$CODE" \
  --input-size 128 128 --only-last-labeled --dataset brats18 --modality 2D \
  --lr 0.01 --train-batch-size 8 --val-batch-size 2 \
  --patience 40 --region-size 40 48 --epoch-num 49 \
  --exp-name-toload "$PRETRAIN" --load-weights \
  --exp-name-toload-rl "$AGENT" \
  --budget-labels 35584 --num-each-iter 64 --al-algorithm ralis --rl-pool 100 \
  --train --test --final-test
