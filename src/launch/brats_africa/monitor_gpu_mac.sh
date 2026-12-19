#!/usr/bin/env bash
# Apple-silicon GPU logger (no sudo). Samples every $2 seconds (default 10) into CSV $1.
# GPU numbers come from the IOAccelerator PerformanceStatistics (ioreg); the phase is
# read from $3 (a file the pipeline writes); process numbers are for the training python.
# Columns: time, phase, device/renderer/tiler utilization %, GPU in-use and allocated
# system memory (MiB), training-process RSS (MiB) and CPU %.
set -u
OUT="$1"; DT="${2:-10}"; PHASE_FILE="$3"
echo "time,phase,device_util_pct,renderer_util_pct,tiler_util_pct,gpu_inuse_mem_mib,gpu_alloc_mem_mib,proc_rss_mib,proc_cpu_pct" > "$OUT"
while true; do
  S=$(ioreg -r -d 1 -w 0 -c IOAccelerator | grep -o '"PerformanceStatistics" = {[^}]*}' | head -1)
  get() { echo "$S" | grep -o "\"$1\"=[0-9]*" | head -1 | cut -d= -f2; }
  DEV=$(get "Device Utilization %"); REN=$(get "Renderer Utilization %"); TIL=$(get "Tiler Utilization %")
  INUSE=$(get "In use system memory"); ALLOC=$(get "Alloc system memory")
  PID=$(pgrep -f "(run|train_supervised)\.py --" | head -1)
  if [[ -n "$PID" ]]; then read -r RSS CPU < <(ps -o rss=,%cpu= -p "$PID"); else RSS=0; CPU=0; fi
  PH=$(cat "$PHASE_FILE" 2>/dev/null || echo idle)
  printf '%s,%s,%s,%s,%s,%d,%d,%d,%s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$PH" "${DEV:-}" "${REN:-}" "${TIL:-}" \
    $(( ${INUSE:-0} / 1048576 )) $(( ${ALLOC:-0} / 1048576 )) $(( ${RSS:-0} / 1024 )) "${CPU:-0}" >> "$OUT"
  [[ "$PH" == "finished" ]] && exit 0
  sleep "$DT"
done
