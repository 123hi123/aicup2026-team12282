#!/usr/bin/env bash
# v20 white-point hotspot selection driver (docs/v20_hotspot/原理說明.md): small resumable step runner modelled on
# run_v2.sh. Registered steps: V20_palette -> V20_validate -> V20_select (CPU, no training), then the gated CNR
# challenger C_data (cpu) -> C_logo_G01..G04, C_cf_f0..f4 (GPU TRAINING: refused unless AICUP_CNR_TRAIN_APPROVED=1)
# -> C_eval (cpu). A plain `bash src/run_v20.sh` therefore stops at C_logo_G01 (exit 2) without the approval.
#
#   cd ~/aicup/plan_v2 && bash src/run_v20.sh                 # run every pending step (self-logging)
#   bash src/run_v20.sh --dry-run                             # registry + done/pending + ETA, runs nothing
#   bash src/run_v20.sh --tests                               # unit tests (tests/test_s6v20.py, test_s6cnr.py) first
#   bash src/run_v20.sh --only V20_select --force             # re-run one step;  --from ID / --to ID: a range
#   AICUP_CNR_TRAIN_APPROVED=1 bash src/run_v20.sh --from C_logo_G01 --to C_eval   # CNR training (after approval)
#
# Options:
#   --from ID / --to ID / --only ID   step range (registry order); default: all registered steps
#   --force          clear the DONE flags of the steps in range first (they run again)
#   --tests          run tests/test_s6v20.py and tests/test_s6cnr.py on CPU before the steps (a failure stops the run)
#   --retries N      re-run a failed step up to N more times after RETRY_WAIT s (default 1; exit codes 2 / 130 / 143
#                    are never retried)
#   --workers N      CPU workers of the steps (default: run.workers of configs/v20.yaml)
#   --no-gpu-lock    do NOT take /tmp/aicup_gpu.lock per GPU step. Only for a driver started under an outer
#                    `flock /tmp/aicup_gpu.lock bash src/run_v20.sh ...` (detected automatically anyway): a GPU step
#                    whose lock is held neither by this driver nor by an ancestor process is refused (exit 2).
#   --dry-run        print the plan / status / ETA and exit
#
# Resumability: a step that succeeded writes logs/run_v20/<ID>.DONE (json) and is skipped afterwards.
# Logging: step events -> stdout + logs/run_v20.log, full step output -> logs/run_v20_steps/<ID>.log, one json line
# per attempt -> logs/timing.jsonl. CPU steps run with CUDA_VISIBLE_DEVICES="" (they never see the GPU); GPU steps
# run strictly sequentially under flock /tmp/aicup_gpu.lock (taken here per step, or held by an ancestor) and only
# then get AICUP_GPU_LOCK_HELD=1 (V.require_gpu_lock). PYTHONDONTWRITEBYTECODE=1: nothing is ever written into plan_v1.
#
# Extending: append `add ID EST_MIN KIND CMD...` lines in the registry block below (KIND cpu|gpu; registry order =
# run order). Nothing else needs to change.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLAN_MAIN="$(dirname "$HERE")"                 # plan_v2 code tree (src, configs, tests)
ROOT="${AICUP_ROOT:-$(dirname "$PLAN_MAIN")}"  # ~/aicup

FROM=""; TO=""; ONLY=""; DRY=0; RETRIES=1; WORKERS=""; FORCE=0; TESTS=0; GPU_LOCK=1
RETRY_WAIT="${RETRY_WAIT:-30}"
LOCK_FILE="/tmp/aicup_gpu.lock"
need_arg() { if [[ $# -lt 2 ]]; then echo "run_v20: $1 needs a value" >&2; exit 2; fi; }
while [[ $# -gt 0 ]]; do
    case "$1" in
        --from) need_arg "$@"; FROM="$2"; shift ;;
        --to) need_arg "$@"; TO="$2"; shift ;;
        --only) need_arg "$@"; ONLY="$2"; shift ;;
        --force) FORCE=1 ;;
        --tests) TESTS=1 ;;
        --retries) need_arg "$@"; RETRIES="$2"; shift ;;
        --workers) need_arg "$@"; WORKERS="$2"; shift ;;
        --no-gpu-lock) GPU_LOCK=0 ;;
        --dry-run) DRY=1 ;;
        -h|--help) sed -n '2,/^set -euo pipefail/p' "${BASH_SOURCE[0]}" | sed '$d'; exit 0 ;;
        *) echo "run_v20: unknown argument $1" >&2; exit 2 ;;
    esac
    shift
done
for _n in "$RETRIES" "$WORKERS"; do
    if [[ -n "$_n" && ! "$_n" =~ ^[0-9]+$ ]]; then
        echo "run_v20: --retries / --workers need a non-negative integer (got $_n)" >&2; exit 2
    fi
done
if [[ -n "$ONLY" ]]; then FROM="$ONLY"; TO="$ONLY"; fi

# ----------------------------------------------------------------------------------------------- environment
export AICUP_ROOT="$ROOT"
export AICUP_PLAN="${AICUP_PLAN:-$ROOT/plan_v2}"
if [[ "$(realpath -m "$AICUP_PLAN")" == "$(realpath -m "$ROOT/plan_v1")" ]]; then
    echo "run_v20: refusing to use the read-only plan_v1 tree as output tree" >&2; exit 2
fi
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
LOGS="$AICUP_PLAN/logs"
FLAGS="$LOGS/run_v20"
STEPLOG="$LOGS/run_v20_steps"
cd "$PLAN_MAIN"
if [[ ! -f "$ROOT/.venv/bin/activate" ]]; then
    echo "run_v20: $ROOT/.venv/bin/activate not found (run on the training machine: ssh biglaptop)" >&2; exit 2
fi
# shellcheck disable=SC1091
source "$ROOT/.venv/bin/activate"
PY="python -B"
if [[ -z "$WORKERS" ]]; then
    WORKERS="$($PY -c 'import yaml; print(int((yaml.safe_load(open("configs/v20.yaml")).get("run") or {}).get("workers", 12)))' 2>/dev/null || echo 12)"
fi
ts() { date '+%Y-%m-%d %H:%M:%S'; }

# ----------------------------------------------------------------------------------------------- step registry
# add ID EST_MIN KIND(cpu|gpu) CMD...   (registry order = run order; append new steps at the end of this block)
STEP_IDS=(); STEP_EST=(); STEP_KIND=(); STEP_CMD=()
add() {
    local id=$1 est=$2 kind=$3
    shift 3
    if [[ $kind != cpu && $kind != gpu ]]; then echo "run_v20: step $id: KIND must be cpu or gpu" >&2; exit 2; fi
    STEP_IDS+=("$id"); STEP_EST+=("$est"); STEP_KIND+=("$kind")
    STEP_CMD+=("$(printf '%q ' "$@")")
}

add V20_palette 0.5 cpu $PY src/s6v20_core.py prep --workers "$WORKERS"           # 2.1 + 3.1 + 4.2 adjacency
add V20_validate 3 cpu $PY src/s6v20_validate.py --workers "$WORKERS"             # ours vs doc -> diagnostics
add V20_select 1.5 cpu $PY src/s6v20_select.py --variant both --workers "$WORKERS" # V20a replace / V20b union
# (append further steps here, e.g.:  add V21_train 90 gpu $PY src/<script>.py ...)
# CNR = colour-native white-point ranker, a GATED trained challenger of the v20 formula (src/s6cnr_*.py, v20.yaml cnr:).
# The gpu steps TRAIN and refuse to start (exit 2) unless the user approved: AICUP_CNR_TRAIN_APPROVED=1. C_eval writes
# diagnostics/cnr_gates.{md,json} and sub_v2_V20c_cnr.json only if gates G1 and G2 both pass.
add C_data 5 cpu $PY src/s6cnr_data.py --workers "$WORKERS"                       # crops, pseudo-labels, folds
add C_logo_G01 2 gpu $PY src/s6cnr_train.py --run logo_G01                        # leave-one-group-out (G1)
add C_logo_G02 2 gpu $PY src/s6cnr_train.py --run logo_G02
add C_logo_G03 2 gpu $PY src/s6cnr_train.py --run logo_G03
add C_logo_G04 2 gpu $PY src/s6cnr_train.py --run logo_G04
add C_cf_f0 2 gpu $PY src/s6cnr_train.py --run cf_f0                              # test cross-fit (G2, submission)
add C_cf_f1 2 gpu $PY src/s6cnr_train.py --run cf_f1
add C_cf_f2 2 gpu $PY src/s6cnr_train.py --run cf_f2
add C_cf_f3 2 gpu $PY src/s6cnr_train.py --run cf_f3
add C_cf_f4 2 gpu $PY src/s6cnr_train.py --run cf_f4
add C_eval 1.5 cpu $PY src/s6cnr_eval.py --workers "$WORKERS"                     # gates G1 / G2 -> report

# ----------------------------------------------------------------------------------------------- range
index_of() {
    local i
    for i in "${!STEP_IDS[@]}"; do
        if [[ "${STEP_IDS[$i]}" == "$1" ]]; then echo "$i"; return 0; fi
    done
    echo "run_v20: unknown step $1 (registered: ${STEP_IDS[*]})" >&2
    return 1
}
N=${#STEP_IDS[@]}
FROM_I=0; TO_I=$((N - 1))
if [[ -n "$FROM" ]]; then FROM_I=$(index_of "$FROM") || exit 2; fi
if [[ -n "$TO" ]]; then TO_I=$(index_of "$TO") || exit 2; fi
if (( FROM_I > TO_I )); then echo "run_v20: --from $FROM comes after --to $TO" >&2; exit 2; fi
in_range() { (( $1 >= FROM_I && $1 <= TO_I )); }

status_of() {   # done | pending | out-of-range
    local i=$1
    if ! in_range "$i"; then echo "out-of-range"
    elif [[ $FORCE == 1 ]]; then echo "pending(force)"
    elif [[ -f "$FLAGS/${STEP_IDS[$i]}.DONE" ]]; then echo "done"
    else echo "pending"; fi
}

eta_min() {     # minutes of the pending steps in range (awk: estimates may be fractional)
    local i tot="0"
    for i in "${!STEP_IDS[@]}"; do
        case "$(status_of "$i")" in pending*) tot="$tot + ${STEP_EST[$i]}" ;; esac
    done
    awk "BEGIN { printf \"%.1f\", $tot }"
}

if [[ $DRY == 1 ]]; then
    echo "run_v20 plan  PLAN=$AICUP_PLAN  steps=${STEP_IDS[$FROM_I]}..${STEP_IDS[$TO_I]}  workers=$WORKERS" \
         " retries=$RETRIES  tests=$TESTS  force=$FORCE"
    for i in "${!STEP_IDS[@]}"; do
        printf '%-16s %6s min  %-4s %-15s %s\n' "${STEP_IDS[$i]}" "${STEP_EST[$i]}" "${STEP_KIND[$i]}" \
            "$(status_of "$i")" "${STEP_CMD[$i]}"
    done
    m=$(eta_min)
    echo "ETA: ${m} min of pending steps (finish ~$(date -d "+$(awk "BEGIN { printf \"%d\", $m * 60 }") seconds" '+%H:%M'))"
    exit 0
fi

# ----------------------------------------------------------------------------------------------- run
mkdir -p "$LOGS" "$FLAGS" "$STEPLOG"
exec > >(tee -a "$LOGS/run_v20.log") 2>&1
trap 'echo "[$(ts)] run_v20 interrupted"; exit 130' INT TERM
echo "================================================================================================"
echo "[$(ts)] run_v20 start  PLAN=$AICUP_PLAN  steps=${STEP_IDS[$FROM_I]}..${STEP_IDS[$TO_I]}  workers=$WORKERS" \
     " retries=$RETRIES  tests=$TESTS  force=$FORCE  host=$(hostname)  ETA $(eta_min) min"

if [[ $FORCE == 1 ]]; then
    for i in "${!STEP_IDS[@]}"; do
        if in_range "$i" && [[ -f "$FLAGS/${STEP_IDS[$i]}.DONE" ]]; then
            rm -f "$FLAGS/${STEP_IDS[$i]}.DONE"; echo "[$(ts)] --force: cleared ${STEP_IDS[$i]}"
        fi
    done
    FORCE=0
fi

if [[ $TESTS == 1 ]]; then
    for _t in tests/test_s6v20.py tests/test_s6cnr.py; do
        [[ -f "$_t" ]] || continue
        _tl="$STEPLOG/tests_$(basename "$_t" .py).log"
        echo "[$(ts)] >>> unit tests (CPU): $PY $_t  log: $_tl"
        if ( export CUDA_VISIBLE_DEVICES=""; $PY "$_t" ) > "$_tl" 2>&1; then
            echo "[$(ts)] <<< unit tests: $(tail -n 1 "$_tl")"
        else
            echo "[$(ts)] !!! unit tests FAILED -- last lines of $_tl:"
            tail -n 40 "$_tl" | sed 's/^/    | /'
            exit 1
        fi
    done
fi

LOCK_FD=""
lock_held_by_ancestor() {   # is the GPU lock flock'ed by one of our ancestors (outer `flock ... run_v20.sh`)?
    local ino holders h p
    [[ -e "$LOCK_FILE" ]] || return 1
    ino=$(stat -c %i "$LOCK_FILE" 2>/dev/null) || return 1
    holders=$(awk -v ino="$ino" '$2 == "FLOCK" { n = split($6, a, ":"); if (a[n] == ino) print $5 }' /proc/locks \
              2>/dev/null || true)
    for h in $holders; do
        p=$$
        while [[ -n "$p" && "$p" -gt 1 ]]; do
            [[ "$p" == "$h" ]] && return 0
            p=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')
        done
    done
    return 1
}
if [[ $GPU_LOCK == 1 ]] && lock_held_by_ancestor; then
    echo "[$(ts)] $LOCK_FILE is already held by an ancestor process -> per-step GPU locking off (no self-deadlock)"
    GPU_LOCK=0
fi
gpu_acquire() {
    local t0
    exec {LOCK_FD}>>"$LOCK_FILE"
    if ! flock -n "$LOCK_FD"; then
        t0=$(date +%s)
        echo "[$(ts)]     waiting for $LOCK_FILE (held by another job)"
        flock "$LOCK_FD"
        echo "[$(ts)]     got $LOCK_FILE after $(( $(date +%s) - t0 )) s"
    fi
}
gpu_release() {
    if [[ -n "$LOCK_FD" ]]; then
        flock -u "$LOCK_FD" 2>/dev/null || true
        exec {LOCK_FD}>&-
        LOCK_FD=""
    fi
}

run_step() {
    local i=$1
    local id=${STEP_IDS[$i]} est=${STEP_EST[$i]} kind=${STEP_KIND[$i]} cmd=${STEP_CMD[$i]}
    local flag="$FLAGS/$id.DONE" log="$STEPLOG/$id.log"
    if [[ -f "$flag" ]]; then echo "[$(ts)] --- $id done -> skip"; return 0; fi
    local locked=0
    [[ $kind == gpu && $GPU_LOCK == 1 ]] && locked=1
    if [[ $kind == gpu ]] && (( ! locked )) && ! lock_held_by_ancestor; then
        echo "[$(ts)] !!! $id is a GPU step: refused without $LOCK_FILE (drop --no-gpu-lock, or start the driver as"
        echo "[$(ts)]     flock $LOCK_FILE bash src/run_v20.sh ...)"
        exit 2
    fi
    echo "[$(ts)] >>> $id  ($kind, est ${est} min$( ((locked)) && echo ", $LOCK_FILE"))  log: $log"
    echo "[$(ts)]     \$ $cmd"
    if ((locked)); then gpu_acquire; fi
    local attempt=0 max_att=$((RETRIES + 1)) t0 sec rc=0 t_first
    t_first=$(date +%s)
    while :; do
        attempt=$((attempt + 1))
        echo "==== [$(ts)] $id :: attempt $attempt/$max_att :: $cmd" >> "$log"
        t0=$(date +%s)
        if [[ $kind == gpu ]]; then
            if ( export AICUP_GPU_LOCK_HELD=1; eval "$cmd" ) >> "$log" 2>&1; then rc=0; else rc=$?; fi
        else                         # CPU steps never see the GPU
            if ( export CUDA_VISIBLE_DEVICES=""; eval "$cmd" ) >> "$log" 2>&1; then rc=0; else rc=$?; fi
        fi
        sec=$(( $(date +%s) - t0 ))
        printf '{"name": "run_v20/%s", "sec": %d, "end": "%s", "rc": %d, "attempt": %d, "kind": "%s", "est_min": %s}\n' \
            "$id" "$sec" "$(ts)" "$rc" "$attempt" "$kind" "$est" >> "$LOGS/timing.jsonl"
        (( rc == 0 )) && break
        if (( rc == 2 || rc == 130 || rc == 143 || attempt >= max_att )); then break; fi
        echo "[$(ts)] !!! $id failed (rc=$rc, attempt $attempt/$max_att) after ${sec}s -- last lines:"
        tail -n 15 "$log" | sed 's/^/    | /'
        echo "[$(ts)]     retrying $id in ${RETRY_WAIT}s"
        sleep "$RETRY_WAIT"
    done
    if ((locked)); then gpu_release; fi
    sec=$(( $(date +%s) - t_first ))
    if (( rc != 0 )); then
        echo "[$(ts)] !!! FAILED $id (rc=$rc, $attempt attempt(s)) after ${sec}s -- last lines of $log:"
        tail -n 40 "$log" | sed 's/^/    | /'
        echo "[$(ts)] fix the problem and re-run the same command to resume at $id"
        exit "$rc"
    fi
    printf '{"step": "%s", "sec": %d, "end": "%s", "est_min": %s, "kind": "%s", "attempts": %d}\n' \
        "$id" "$sec" "$(ts)" "$est" "$kind" "$attempt" > "$flag.tmp.$$"
    mv -f "$flag.tmp.$$" "$flag"
    echo "[$(ts)] <<< $id ok  $(printf '%dm%02ds' $((sec / 60)) $((sec % 60)))$( ((attempt > 1)) && echo "  ($attempt attempts)")"
}

for ((i = FROM_I; i <= TO_I; i++)); do
    run_step "$i"
done
echo "[$(ts)] run_v20 finished  steps=${STEP_IDS[$FROM_I]}..${STEP_IDS[$TO_I]}"
ls -la "$AICUP_PLAN/submissions" | grep -E 'V20|SHA256' | sed 's/^/    /' || true
