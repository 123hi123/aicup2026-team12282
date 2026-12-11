#!/usr/bin/env bash
# GPU telemetry logger for plan_v1: appends one nvidia-smi CSV row every INTERVAL seconds to logs/gpu_monitor.csv.
#
#   bash src/gpu_monitor.sh start [INTERVAL]   # daemonise (nohup), single instance (pid file + flock)
#   bash src/gpu_monitor.sh stop
#   bash src/gpu_monitor.sh status
#   bash src/gpu_monitor.sh run   [INTERVAL]   # foreground loop (what `start` launches)
#
# Columns: timestamp, utilization.gpu [%], memory.used [MiB], memory.total [MiB], temperature.gpu [C],
#          power.draw [W], clocks.sm [MHz], pstate, clocks_throttle_reasons.active (bitmask)
# Paths follow common.py: logs go to $AICUP_PLAN/logs (default: the plan dir containing this script).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLAN_DIR="${AICUP_PLAN:-$(dirname "$HERE")}"
LOG_DIR="$PLAN_DIR/logs"
CSV="$LOG_DIR/gpu_monitor.csv"
PID_FILE="$LOG_DIR/gpu_monitor.pid"
LOCK_FILE="/tmp/aicup_gpu_monitor.lock"
INTERVAL="${2:-30}"
FIELDS="timestamp,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,clocks.sm,pstate,clocks_throttle_reasons.active"
HEADER="timestamp,util_gpu_pct,mem_used_mib,mem_total_mib,temp_c,power_w,sm_clock_mhz,pstate,throttle_reasons"

mkdir -p "$LOG_DIR"

is_running() {
    [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null
}

run_loop() {
    exec 9>"$LOCK_FILE"
    if ! flock -n 9; then
        echo "gpu_monitor: another instance holds $LOCK_FILE - exiting" >&2
        exit 0
    fi
    [[ -s "$CSV" ]] || echo "$HEADER" > "$CSV"
    echo $$ > "$PID_FILE"
    trap 'rm -f "$PID_FILE"' EXIT
    trap 'exit 0' TERM INT
    while true; do
        # one row per GPU; ignore transient nvidia-smi failures instead of dying
        # (children close fd 9 so a stale sleep never keeps the single-instance lock)
        nvidia-smi --query-gpu="$FIELDS" --format=csv,noheader,nounits 2>/dev/null 9>&- \
            | sed 's/, /,/g' >> "$CSV" 9>&- || true
        sleep "$INTERVAL" 9>&- &
        wait $! || true      # interruptible sleep so stop/TERM takes effect immediately
    done
}

case "${1:-status}" in
    run)
        run_loop
        ;;
    start)
        if is_running; then
            echo "gpu_monitor already running (pid $(cat "$PID_FILE")) -> $CSV"
            exit 0
        fi
        nohup setsid bash "$HERE/gpu_monitor.sh" run "$INTERVAL" < /dev/null >> "$LOG_DIR/gpu_monitor.out" 2>&1 &
        sleep 1
        if is_running; then
            echo "gpu_monitor started (pid $(cat "$PID_FILE"), every ${INTERVAL}s) -> $CSV"
        else
            echo "gpu_monitor failed to start; see $LOG_DIR/gpu_monitor.out" >&2
            exit 1
        fi
        ;;
    stop)
        if is_running; then
            kill "$(cat "$PID_FILE")" && echo "gpu_monitor stopped"
        else
            echo "gpu_monitor not running"
        fi
        ;;
    status)
        if is_running; then
            echo "running (pid $(cat "$PID_FILE")); rows: $(($(wc -l < "$CSV") - 1)) -> $CSV"
            tail -n 1 "$CSV"
        else
            echo "not running"
        fi
        ;;
    *)
        echo "usage: $0 {start|stop|status|run} [interval_s]" >&2
        exit 2
        ;;
esac
