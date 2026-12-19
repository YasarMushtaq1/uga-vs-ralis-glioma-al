#!/usr/bin/env bash
# BraTS-Africa, fair rerun: UGA and RALIS, both seeds, using ralmis_fair/
# (ralmis/ + the 4-line load_models fix, so both methods really start from the supervised initializer).
# Same data, split, initializers, frozen policy, seeds, budget and flags as the original runs.
# Both methods are tested with their validation-best checkpoint (final_test).
# Safe to re-run: finished runs are skipped.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=/opt/homebrew/Caskroom/miniconda/base/envs/uga-mac/bin/python
CODE="$HERE/ralmis_fair"; DATA="$HERE/processed/"; CKPT="$HERE/results"
LOG="$HERE/logs/fair"; mkdir -p "$LOG"
AGENT="africa/ralis_policy_brats18"
COMMON=(--checkpointer --ckpt-path "$CKPT" --data-path "$DATA" --code-path "$CODE"
  --input-size 128 128 --only-last-labeled --dataset brats18 --modality 2D
  --lr 0.01 --train-batch-size 8 --val-batch-size 2 --patience 40 --region-size 40 48 --epoch-num 49
  --load-weights --budget-labels 1536 --num-each-iter 64 --rl-pool 100 --train --test --final-test)
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG/timeline.txt"; }
cd "$CODE"
for s in 1 2; do
  if [[ $s == 1 ]]; then SEED=20; INIT=africa; else SEED=592; INIT=africa_seed2; fi
  for m in uga ralis; do
    EXP="africa_fair/seed$s/${m}_1536"
    [[ -f "$CKPT/$EXP/DONE" ]] && { say "skip  seed$s $m (done)"; continue; }
    mkdir -p "$CKPT/$EXP"
    say "start seed$s $m"
    if [[ $m == uga ]]; then
      "$PY" -u run.py --exp-name "$EXP" --seed $SEED "${COMMON[@]}" \
        --exp-name-toload "$INIT/supervised_init" --al-algorithm bald --bald-iter 20 >> "$LOG/seed${s}_$m.log" 2>&1
    else
      "$PY" -u run.py --full-res --exp-name "$EXP" --seed $SEED "${COMMON[@]}" \
        --exp-name-toload "$INIT/supervised_init_brats18fmt" --exp-name-toload-rl "$AGENT" --al-algorithm ralis >> "$LOG/seed${s}_$m.log" 2>&1
    fi
    touch "$CKPT/$EXP/DONE"; say "end   seed$s $m"
  done
done
say "all four runs complete"
