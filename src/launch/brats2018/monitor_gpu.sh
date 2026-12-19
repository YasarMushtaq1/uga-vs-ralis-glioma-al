#!/usr/bin/env bash
set -euo pipefail

OUT="${UGA_ROOT:?set UGA_ROOT}/results/ralis/evaluation/run_01/gpu_monitor.csv"
if [[ ! -f "$OUT" ]]; then
  echo "timestamp,utilization_percent,memory_used_mib,memory_total_mib,temperature_c" > "$OUT"
fi

while pgrep -f 'run.py.*ralis/evaluation/run_01' >/dev/null; do
  values=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits)
  echo "$(date --iso-8601=seconds),$values" >> "$OUT"
  sleep 5
done
