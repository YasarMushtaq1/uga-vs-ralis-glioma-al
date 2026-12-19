#!/usr/bin/env bash
# UGA validation on BraTS-Africa (95 gliomas) on an Apple M1 Pro (MPS).
# Same protocol as the BraTS2018 run, except: supervised initialization is capped
# at 250 epochs (BraTS2018 stopped at 200) and UGA runs the matched low-label
# budget of 1,536 regions (24 rounds x 64) so the whole job fits in < 1 day.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${UGA_PYTHON:?set UGA_PYTHON to the Python of the MPS environment}"
CODE="$HERE/ralmis"; DATA="$HERE/processed/"; CKPT="$HERE/results"
SUP="africa/supervised_init"; UGA="africa/uga_1536"
mkdir -p "$CKPT/africa" "$HERE/logs"
cd "$CODE"

stamp() { date '+%Y-%m-%d %H:%M:%S'; }

if [[ ! -f "$CKPT/$SUP/best_jaccard_val.pth" || ! -f "$CKPT/$SUP/DONE" ]]; then
  echo "$(stamp) START supervised initialization"
  mkdir -p "$CKPT/$SUP"
  "$PY" -u train_supervised.py --exp-name "$SUP" --checkpointer --ckpt-path "$CKPT" \
    --data-path "$DATA" --code-path "$CODE" --dataset brats18 --modality 2D \
    --input-size 128 128 --lr 0.01 --train-batch-size 8 --val-batch-size 2 \
    --epoch-num 250 --patience 40 --test --final-test --snapshot best_jaccard_val.pth \
    --seed 234 > "$HERE/logs/supervised_init.log" 2>&1
  touch "$CKPT/$SUP/DONE"
  echo "$(stamp) END supervised initialization"
fi

echo "$(stamp) START UGA (1,536 regions)"
mkdir -p "$CKPT/$UGA"
# UGA is selected through the upstream RALMIS option names (--al-algorithm bald, --bald-iter).
"$PY" -u run.py --exp-name "$UGA" --seed 20 --checkpointer --ckpt-path "$CKPT" \
  --data-path "$DATA" --code-path "$CODE" --input-size 128 128 --only-last-labeled \
  --dataset brats18 --modality 2D --lr 0.01 --train-batch-size 8 --val-batch-size 2 \
  --patience 40 --region-size 40 48 --epoch-num 49 \
  --exp-name-toload "$SUP" --load-weights --budget-labels 1536 --num-each-iter 64 \
  --al-algorithm bald --rl-pool 100 --bald-iter 20 --train --test --final-test \
  > "$HERE/logs/uga_1536.log" 2>&1
touch "$CKPT/$UGA/DONE"
echo "$(stamp) END UGA -- pipeline complete"
