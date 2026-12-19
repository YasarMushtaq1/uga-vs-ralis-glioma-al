#!/usr/bin/env bash
set -euo pipefail

# Prepared from the frozen protocol and upstream exp2b_brats18_train.sh.
# This launcher is intentionally not invoked by UGA finalization.
ROOT="${UGA_ROOT:?set UGA_ROOT to the working directory (see README)}"
PY="${UGA_PYTHON:-python}"
CODE="$ROOT/third_party/ralmis_working"
DATA="$ROOT/data/processed/"
CKPT="$ROOT/results"
EXP="ralis/agent_training"

if [[ ! -f "$ROOT/results/uga/run_01/COMPLETE.json" ]]; then
  echo "Refusing to start: UGA run_01 is not frozen complete." >&2
  exit 2
fi
if [[ -e "$ROOT/results/$EXP/policy_last_jaccard_val.pth" || -e "$ROOT/results/$EXP/labeled_set_0.txt" ]]; then
  if [[ ! -f "$ROOT/results/$EXP/ralis_episode_restart.pt" ]]; then
    echo "Refusing launch: partial agent state exists without a restart-safe checkpoint." >&2
    exit 3
  fi
  echo "Restart checkpoint found; resuming from the last completed episode."
fi
if ! "$PY" -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() and torch.cuda.device_count() == 1 else 1)'; then
  echo "Refusing to start: exactly one CUDA GPU must be available." >&2
  exit 4
fi

mkdir -p "$ROOT/results/$EXP"
exec > >(tee -a "$ROOT/results/$EXP/console.log") 2>&1
cd "$CODE"
exec "$PY" -u run.py --full-res --exp-name "$EXP" \
  --seed 55 --checkpointer --ckpt-path "$CKPT" --data-path "$DATA" --code-path "$CODE" \
  --input-size 128 128 --only-last-labeled --dataset brats18 --modality 2D \
  --lr 0.01 --train-batch-size 32 --val-batch-size 8 \
  --patience 30 --region-size 40 48 --epoch-num 50 \
  --rl-episodes 50 --rl-buffer 600 --lr-dqn 0.001 --dqn-epochs 9 \
  --budget-labels 1536 --num-each-iter 16 --al-algorithm ralis --rl-pool 50
