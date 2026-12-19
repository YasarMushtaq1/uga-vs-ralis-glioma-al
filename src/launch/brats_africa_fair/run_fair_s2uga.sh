#!/usr/bin/env bash
# Parallel helper: runs seed-2 UGA of the fair rerun (identical settings to run_fair.sh).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=/opt/homebrew/Caskroom/miniconda/base/envs/uga-mac/bin/python
CODE="$HERE/ralmis_fair"; DATA="$HERE/processed/"; CKPT="$HERE/results"; LOG="$HERE/logs/fair"
cd "$CODE"
echo "$(date '+%F %T') start seed2 uga (parallel driver)" | tee -a "$LOG/timeline.txt"
"$PY" -u run.py --exp-name africa_fair/seed2/uga_1536 --seed 592 --checkpointer --ckpt-path "$CKPT" --data-path "$DATA" --code-path "$CODE" \
  --input-size 128 128 --only-last-labeled --dataset brats18 --modality 2D --lr 0.01 --train-batch-size 8 --val-batch-size 2 \
  --patience 40 --region-size 40 48 --epoch-num 49 --load-weights --budget-labels 1536 --num-each-iter 64 --rl-pool 100 --train --test --final-test \
  --exp-name-toload africa_seed2/supervised_init --al-algorithm bald --bald-iter 20 >> "$LOG/seed2_uga.log" 2>&1
echo "$(date '+%F %T') end   seed2 uga (parallel driver)" | tee -a "$LOG/timeline.txt"
