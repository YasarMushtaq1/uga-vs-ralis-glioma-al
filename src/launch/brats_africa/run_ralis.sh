#!/usr/bin/env bash
# RALIS on BraTS-Africa with the frozen BraTS2018 policy (episode 50, online net,
# SHA-256 962f7d3a...). Greedy actions, no DQN updates -- same as the BraTS2018
# RALIS evaluation. Same initializer, split, seed and 1,536-region budget as UGA.
# NOTE: upstream --train is store_false, so passing --train DISABLES DQN updates (frozen policy).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${UGA_PYTHON:?set UGA_PYTHON to the Python of the MPS environment}"
CODE="$HERE/ralmis"; DATA="$HERE/processed/"; CKPT="$HERE/results"
# The upstream loader infers 4 classes only when the initializer folder name contains
# "brats18", so this symlink points to the same BraTS-Africa initializer (same weights).
SUP="africa/supervised_init_brats18fmt"; AGENT="africa/ralis_policy_brats18"; EXP="africa/ralis_1536"
test -f "$CKPT/$AGENT/policy_last_jaccard_val.pth"
test -f "$CKPT/$SUP/best_jaccard_val.pth"
mkdir -p "$CKPT/$EXP" "$HERE/logs"
cd "$CODE"
stamp() { date '+%Y-%m-%d %H:%M:%S'; }
echo "$(stamp) START RALIS (1,536 regions, frozen BraTS2018 policy)"
"$PY" -u run.py --full-res --exp-name "$EXP" --seed 20 --checkpointer --ckpt-path "$CKPT" \
  --data-path "$DATA" --code-path "$CODE" --input-size 128 128 --only-last-labeled \
  --dataset brats18 --modality 2D --lr 0.01 --train-batch-size 8 --val-batch-size 2 \
  --patience 40 --region-size 40 48 --epoch-num 49 \
  --exp-name-toload "$SUP" --load-weights --exp-name-toload-rl "$AGENT" \
  --budget-labels 1536 --num-each-iter 64 --al-algorithm ralis --rl-pool 100 --train \
  --test --final-test > "$HERE/logs/ralis_1536.log" 2>&1
touch "$CKPT/$EXP/DONE"
echo "$(stamp) END RALIS"
