#!/usr/bin/env bash
# BraTS-Africa, second seed: a full independent replicate of R05-R07.
# Identical protocol (split, budget 1,536 = 24 x 64, epochs, lr, frozen BraTS2018
# RALIS policy), only the seeds change:
#   initializer seed 234 -> 592,   active-learning seed 20 -> 592.
# Both methods start from the new seed-2 initializer. GPU usage is logged every
# 10 s to logs/seed2/gpu_usage.csv by monitor_gpu_mac.sh.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${UGA_PYTHON:?set UGA_PYTHON to the Python of the MPS environment}"
CODE="$HERE/ralmis"; DATA="$HERE/processed/"; CKPT="$HERE/results"
S2="africa_seed2"; SUP="$S2/supervised_init"; SUPFMT="$S2/supervised_init_brats18fmt"
UGA="$S2/uga_1536"; RAL="$S2/ralis_1536"; AGENT="africa/ralis_policy_brats18"
INIT_SEED=592; AL_SEED=592
LOG="$HERE/logs/seed2"; PHASE="$LOG/phase.txt"
mkdir -p "$CKPT/$S2" "$LOG"
test -f "$CKPT/$AGENT/policy_last_jaccard_val.pth"
stamp() { date '+%Y-%m-%d %H:%M:%S'; }
phase() { echo "$1" > "$PHASE"; echo "$(stamp) $1" | tee -a "$LOG/timeline.log"; }

phase idle_baseline
bash "$HERE/monitor_gpu_mac.sh" "$LOG/gpu_usage.csv" 10 "$PHASE" &
MON=$!
trap 'kill $MON 2>/dev/null || true' EXIT
sleep 60                                   # 1 min idle baseline for the GPU log
cd "$CODE"

if [[ ! -f "$CKPT/$SUP/DONE" ]]; then
  phase init_start; mkdir -p "$CKPT/$SUP"
  "$PY" -u train_supervised.py --exp-name "$SUP" --checkpointer --ckpt-path "$CKPT" \
    --data-path "$DATA" --code-path "$CODE" --dataset brats18 --modality 2D \
    --input-size 128 128 --lr 0.01 --train-batch-size 8 --val-batch-size 2 \
    --epoch-num 250 --patience 40 --test --final-test --snapshot best_jaccard_val.pth \
    --seed $INIT_SEED > "$LOG/supervised_init.log" 2>&1
  touch "$CKPT/$SUP/DONE"; phase init_end
fi
ln -sfn supervised_init "$CKPT/$SUPFMT"     # upstream infers 4 classes from "brats18" in the name

if [[ ! -f "$CKPT/$UGA/DONE" ]]; then
  phase uga_start; mkdir -p "$CKPT/$UGA"
  "$PY" -u run.py --exp-name "$UGA" --seed $AL_SEED --checkpointer --ckpt-path "$CKPT" \
    --data-path "$DATA" --code-path "$CODE" --input-size 128 128 --only-last-labeled \
    --dataset brats18 --modality 2D --lr 0.01 --train-batch-size 8 --val-batch-size 2 \
    --patience 40 --region-size 40 48 --epoch-num 49 \
    --exp-name-toload "$SUP" --load-weights --budget-labels 1536 --num-each-iter 64 \
    --al-algorithm bald --rl-pool 100 --bald-iter 20 --train --test --final-test \
    > "$LOG/uga_1536.log" 2>&1
  touch "$CKPT/$UGA/DONE"; phase uga_end
fi

if [[ ! -f "$CKPT/$RAL/DONE" ]]; then
  # NOTE: upstream --train is store_false, so passing --train DISABLES DQN updates (frozen policy).
  phase ralis_start; mkdir -p "$CKPT/$RAL"
  "$PY" -u run.py --full-res --exp-name "$RAL" --seed $AL_SEED --checkpointer --ckpt-path "$CKPT" \
    --data-path "$DATA" --code-path "$CODE" --input-size 128 128 --only-last-labeled \
    --dataset brats18 --modality 2D --lr 0.01 --train-batch-size 8 --val-batch-size 2 \
    --patience 40 --region-size 40 48 --epoch-num 49 \
    --exp-name-toload "$SUPFMT" --load-weights --exp-name-toload-rl "$AGENT" \
    --budget-labels 1536 --num-each-iter 64 --al-algorithm ralis --rl-pool 100 --train \
    --test --final-test > "$LOG/ralis_1536.log" 2>&1
  touch "$CKPT/$RAL/DONE"; phase ralis_end
fi
phase finished
sleep 12
