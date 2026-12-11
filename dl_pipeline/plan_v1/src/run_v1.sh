#!/usr/bin/env bash
# plan_v1 end-to-end pipeline (PLAN.md 四): Stage 0/1 checks -> Stage 2 detectors -> Stage 1b thermal_v2 ->
# Stage 3 crop classifiers -> Stage 4 reasons -> Stage 5 calibration / submissions / report -> verification.
#
#   tmux new -d -s v1 'bash ~/aicup/plan_v1/src/run_v1.sh'                 # full run (self-logs, see below)
#   tmux new -d -s v1s 'bash ~/aicup/plan_v1/src/run_v1.sh --smoke'        # smoke run -> ~/aicup/plan_v1_smoke
#   bash src/run_v1.sh --dry-run                                           # plan + done/pending + ETA, runs nothing
#   bash src/run_v1.sh --from 3            # start at Stage 3 (stages before it are not checked)
#   bash src/run_v1.sh --only 2            # just Stage 2;   --to 4 stops after Stage 4
#
# Options:
#   --smoke            AICUP_SMOKE=1, AICUP_PLAN=~/aicup/plan_v1_smoke (or --plan DIR); folds 0,1; smoke budgets
#   --plan DIR         output tree (default: plan_v1, smoke: plan_v1_smoke)
#   --folds 0,1,..     folds to train / predict (default: full 0..4, smoke 0,1)
#   --from S / --to S / --only S   S in {0,1,2,1b,3,4,5,V} (pipeline order: 0 1 2 1b 3 4 5 V)
#   --no-gpu-lock      do NOT take /tmp/aicup_gpu.lock per GPU step.  Default: every GPU step runs while holding the
#                      shared GPU lock (other agents queue on it and may use the GPU between steps, never during one);
#                      if an ancestor process already holds the lock (`flock /tmp/aicup_gpu.lock bash run_v1.sh`) the
#                      per-step locking is switched off automatically (no self-deadlock).
#   --retries N        re-run a failed step up to N more times after RETRY_WAIT s (default: full 2, smoke 1; 0 = stop
#                      at the first failure).  Every step is resumable (Stage 2 resumes from last.pt, Stage 3 / 4 keep
#                      per-model / per-fold outputs, Stage 5 keeps its search state), so a retry continues the work.
#   --workers N        CPU workers for the CPU-parallel steps (default: full 16, smoke 8)
#   --dry-run          print the plan / status / ETA and exit
#
# Resumability: every step writes <PLAN>/logs/run_v1/<step>.DONE (json: sec, end) after it succeeded and is skipped
# afterwards; the stage scripts additionally resume their own sub-steps (per-model DONE flags, part files), so
# re-running this script after a failure / reboot continues where it stopped.  In a FULL run a stage whose
# logs/STAGE_N.DONE exists (written by the stage scripts after a complete run) is skipped entirely; after the last
# step of a stage the script checks that the stage wrote it (smoke runs: written here, the stage scripts never
# write stage flags in smoke mode).
# Logging: concise step events -> stdout + <PLAN>/logs/run_v1.log (self-tee; do not add another `| tee` to the
# same file), full output of each step -> <PLAN>/logs/run_v1_steps/<step>.log, one json line per step ->
# <PLAN>/logs/timing.jsonl, remaining-time estimate -> <PLAN>/logs/ETA.txt (python src/run_stage.py eta).
# GPU: steps run strictly sequentially.  AICUP_GPU_LOCK_HELD=1 is exported so that no stage script takes
# /tmp/aicup_gpu.lock itself (the lock is taken here, per GPU step, or by an outer flock).  Before a GPU step starts
# the driver waits (bounded: GPU_WAIT_MAX_MIN, default full 30 / smoke 5 min) until no other process holds more than
# GPU_WAIT_MB (default 1024) MiB of GPU memory (jobs that ignore the lock).  PYTORCH_CUDA_ALLOC_CONF defaults to
# expandable_segments:True for every step (Stage-2 EO-seg reserves 20.7 of 24 GB; less fragmentation -> fewer OOMs,
# which Ultralytics only recovers from in the first epoch of a run).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLAN_MAIN="$(dirname "$HERE")"                 # ~/aicup/plan_v1 (code + shared caches)
ROOT="$(dirname "$PLAN_MAIN")"                 # ~/aicup
LOCK_FILE=/tmp/aicup_gpu.lock

SMOKE=0; PLAN_DIR=""; FOLDS=""; FROM="0"; TO="V"; GPU_LOCK=1; WORKERS=""; DRY=0; RETRIES=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --smoke) SMOKE=1 ;;
        --plan) PLAN_DIR="$2"; shift ;;
        --folds) FOLDS="$2"; shift ;;
        --from) FROM="$2"; shift ;;
        --to) TO="$2"; shift ;;
        --only) FROM="$2"; TO="$2"; shift ;;
        --gpu-lock) GPU_LOCK=1 ;;              # default (kept for backwards compatibility)
        --no-gpu-lock) GPU_LOCK=0 ;;
        --retries) RETRIES="$2"; shift ;;
        --workers) WORKERS="$2"; shift ;;
        --dry-run) DRY=1 ;;
        -h|--help) sed -n '2,40p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "run_v1: unknown argument $1" >&2; exit 2 ;;
    esac
    shift
done

# ----------------------------------------------------------------------------------------------- environment
if [[ $SMOKE == 1 ]]; then
    export AICUP_SMOKE=1
    export AICUP_PLAN="${PLAN_DIR:-$ROOT/plan_v1_smoke}"
    FOLDS="${FOLDS:-0,1}"
    WORKERS="${WORKERS:-8}"
    RETRIES="${RETRIES:-1}"
    RETRY_WAIT="${RETRY_WAIT:-20}"
    GPU_WAIT_MAX_MIN="${GPU_WAIT_MAX_MIN:-5}"
    MODE=smoke
else
    export AICUP_SMOKE=0
    export AICUP_PLAN="${PLAN_DIR:-$PLAN_MAIN}"
    FOLDS="${FOLDS:-0,1,2,3,4}"
    WORKERS="${WORKERS:-16}"
    RETRIES="${RETRIES:-2}"
    RETRY_WAIT="${RETRY_WAIT:-90}"
    GPU_WAIT_MAX_MIN="${GPU_WAIT_MAX_MIN:-30}"
    MODE=full
fi
if [[ $SMOKE == 1 && "$(realpath -m "$AICUP_PLAN")" == "$(realpath -m "$PLAN_MAIN")" ]]; then
    echo "run_v1: refusing to write smoke outputs into $PLAN_MAIN" >&2; exit 2
fi
export AICUP_GPU_LOCK_HELD=1        # stage scripts must not take the GPU lock themselves (see header)
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
GPU_WAIT_MB="${GPU_WAIT_MB:-1024}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
LOGS="$AICUP_PLAN/logs"
FLAGS="$LOGS/run_v1"
STEPLOG="$LOGS/run_v1_steps"
PLAN_TSV="$LOGS/run_v1_plan.tsv"
mkdir -p "$LOGS" "$FLAGS" "$STEPLOG"
cd "$PLAN_MAIN"
# shellcheck disable=SC1091
source "$ROOT/.venv/bin/activate"
PY=python
IFS=',' read -r -a FOLD_ARR <<< "$FOLDS"

ts() { date '+%Y-%m-%d %H:%M:%S'; }
stage_ord() {   # pipeline order of a stage token
    case "$1" in
        0) echo 0 ;; 1) echo 1 ;; 2) echo 2 ;; 1b|1B) echo 3 ;; 3) echo 4 ;; 4) echo 5 ;; 5) echo 6 ;;
        V|v|verify) echo 7 ;; *) echo "run_v1: bad stage token $1" >&2; exit 2 ;;
    esac
}
FROM_ORD=$(stage_ord "$FROM"); TO_ORD=$(stage_ord "$TO")
in_range() { local o; o=$(stage_ord "$1"); (( o >= FROM_ORD && o <= TO_ORD )); }

# ----------------------------------------------------------------------------------------------- step registry
# add ID STAGE EST_FULL_MIN EST_SMOKE_MIN KIND(cpu|gpu) CMD...   (smoke estimates = measured smoke run, ~22 min total)
# Estimates (minutes) = the build agents' measurements on biglaptop (RTX 5090 Laptop 24 GB), see their reports:
#   Stage 2: EO-seg 30 ep ~100 min/fold (measured 194 s/epoch), EO-obb 40 ep ~45, IR-seg 35 ep ~70 (measured), IR-obb
#            50 ep ~42; inference OOF ~0.5 min / model, test ~1-1.5 min / model; fusion + report ~5 min.
#   Stage 3 (profile reduced): train 4.3 h = per fold EO-convnext 12, EO-swin 17, IR-convnext 6, IR-swin 17 min;
#            prediction (OOF + test + anchor, 2-view TTA) 3.8 h = ~46 min / fold; crops + v2 ~15 min.
#   Stage 4: VLM 2.41 h train + 1.57 h infer + 0.12 h loads = ~49 min / fold (inference capped at 2.5 h in total by
#            the infer_min_p budget -> <= ~55 min / fold); features / clf / MBR ~10 min.
#   Stage 5: search 20-45 min (+5-8 min rescue grid), submit + report ~2 min each.
STEP_IDS=(); STEP_STAGE=(); STEP_EST=(); STEP_KIND=(); STEP_CMD=()
add() {
    local id=$1 st=$2 ef=$3 es=$4 kind=$5
    shift 5
    STEP_IDS+=("$id"); STEP_STAGE+=("$st"); STEP_KIND+=("$kind")
    if [[ $SMOKE == 1 ]]; then STEP_EST+=("$es"); else STEP_EST+=("$ef"); fi
    STEP_CMD+=("$(printf '%q ' "$@" | sed 's/\\,/,/g')")      # commas need no quoting (readability)
}

declare -A S2_TRAIN_EST=([EO_seg]=100 [EO_obb]=45 [IR_seg]=70 [IR_obb]=42)
declare -A S2_TEST_EST=([EO_seg]=1.5 [EO_obb]=1 [IR_seg]=1 [IR_obb]=0.7)
declare -A S3_TRAIN_EST=([EO_convnext]=12 [EO_swin]=17 [IR_convnext]=6 [IR_swin]=17)

# Stage 0 / 1 / 1b produce SHARED caches (plan_v1/cache, splits): they only ever run in the main tree.
if [[ $SMOKE == 0 ]]; then
    add S0_all 0 60 0 gpu $PY src/stage0_all.py
    add S1_folds_preproc 1 30 0 cpu $PY src/stage1_folds_preproc.py
fi

# Stage 2: per fold the 4 detectors (data -> train -> OOF inference right after each model, so every finished fold
# immediately has usable OOF parts), then test inference of all fold models, then fusion + report.
for k in "${FOLD_ARR[@]}"; do
    add "S2_data_f$k" 2 2 0.1 cpu $PY src/stage2_data.py --mod EO,IR --arch seg,obb --folds "$k" --workers "$WORKERS"
    for ma in EO_seg EO_obb IR_seg IR_obb; do
        m=${ma%_*}; a=${ma#*_}
        add "S2_train_${ma}_f$k" 2 "${S2_TRAIN_EST[$ma]}" 0.6 gpu \
            $PY src/stage2_detect.py --mod "$m" --arch "$a" --folds "$k" --steps train
        add "S2_oof_${ma}_f$k" 2 0.6 0.25 gpu \
            $PY src/stage2_detect.py --mod "$m" --arch "$a" --folds "$k" --steps infer_oof
    done
done
for k in "${FOLD_ARR[@]}"; do
    for ma in EO_seg EO_obb IR_seg IR_obb; do
        m=${ma%_*}; a=${ma#*_}
        add "S2_test_${ma}_f$k" 2 "${S2_TEST_EST[$ma]}" 0.1 gpu \
            $PY src/stage2_detect.py --mod "$m" --arch "$a" --folds "$k" --steps infer_test
    done
done
add S2_candidates 2 6 0.1 cpu $PY src/stage2_candidates.py --steps fuse --workers "$WORKERS"
add S2_report 2 5 0.1 cpu $PY src/stage2_candidates.py --steps report --workers "$WORKERS"

# Stage 1b: thermal_v2 GT tables / ECDF (shared cache; already DONE on biglaptop)
if [[ $SMOKE == 0 ]]; then
    add S1b_thermal_v2 1b 2 0 cpu $PY src/stage1b_thermal_v2.py
fi

# Stage 3: crops (gt, aug, oof, test + thermal_v2 tables) -> per fold 4 classifiers, then that fold's predictions
add S3_crops 3 15 0.7 cpu $PY src/stage3_crops.py --folds "$FOLDS" --workers "$WORKERS"
for k in "${FOLD_ARR[@]}"; do
    for ma in EO_convnext EO_swin IR_convnext IR_swin; do
        m=${ma%_*}; a=${ma#*_}
        add "S3_train_${ma}_f$k" 3 "${S3_TRAIN_EST[$ma]}" 0.6 gpu \
            $PY src/stage3_train.py --folds "$k" --mods "$m" --archs "$a"
    done
    add "S3_predict_f$k" 3 46 2.4 gpu $PY src/stage3_infer.py --steps predict --folds "$k"
done
add S3_assemble 3 5 0.2 cpu $PY src/stage3_infer.py --steps assemble

# Stage 4: features -> cause classifier -> VLM per fold (GPU) -> merge -> MBR
add S4_features 4 3 0.2 cpu $PY src/stage4_features.py
add S4_clf 4 6 0.1 cpu $PY src/stage4_clf.py --folds "$FOLDS"
for k in "${FOLD_ARR[@]}"; do
    # wrapper = stage4_vlm.py --folds k --steps train,infer [--set infer_min_p=t] with t bounding the VLM inference
    # time of the stage (AICUP_VLM_INFER_BUDGET_H, default 2.5 h; see run_stage.py vlm_budget)
    add "S4_vlm_f$k" 4 55 1.5 gpu $PY src/run_stage.py vlm --fold "$k" --n-folds "${#FOLD_ARR[@]}"
done
add S4_vlm_merge 4 1 0.05 cpu $PY src/stage4_vlm.py --steps merge
add S4_mbr 4 3 0.05 cpu $PY src/stage4_mbr.py --steps study,mbr

# Stage 5: OOF calibration search -> 3 submissions (official --check inside) -> report
add S5_search 5 45 1.3 cpu $PY src/stage5_search.py --folds "$FOLDS" --workers "$WORKERS"
add S5_submit 5 2 0.1 cpu $PY src/stage5_submit.py --workers "$WORKERS"
add S5_report 5 3 0.1 cpu $PY src/stage5_report.py --workers "$WORKERS"

# Verification of the inter-stage contract on the produced tables (schemas, NaNs, quads, fold hygiene, submissions)
add V_check V 2 0.1 cpu $PY src/run_stage.py check --folds "$FOLDS"

# stage token -> DONE flag written by the stage scripts in a complete FULL run
stage_flag() {
    case "$1" in
        0) echo STAGE_0 ;; 1) echo STAGE_1 ;; 1b) echo STAGE_1B_THERMAL_V2 ;; 2) echo STAGE_2 ;;
        3) echo STAGE_3 ;; 4) echo STAGE_4 ;; 5) echo STAGE_5 ;; V) echo STAGE_V1_CHECK ;;
    esac
}

write_plan() {
    : > "$PLAN_TSV.tmp"
    local i
    for i in "${!STEP_IDS[@]}"; do
        printf '%s\t%s\t%s\t%s\t%s\n' "${STEP_IDS[$i]}" "${STEP_STAGE[$i]}" "${STEP_EST[$i]}" "${STEP_KIND[$i]}" \
            "${STEP_CMD[$i]}" >> "$PLAN_TSV.tmp"
    done
    mv "$PLAN_TSV.tmp" "$PLAN_TSV"
}

write_eta() { $PY src/run_stage.py eta --mode "$MODE" --from "$FROM" --to "$TO" >/dev/null 2>&1 || true; }

# ----------------------------------------------------------------------------------------------- dry run
write_plan
if [[ $DRY == 1 ]]; then
    for i in "${!STEP_IDS[@]}"; do
        st=${STEP_STAGE[$i]}
        if ! in_range "$st"; then s="out-of-range"
        elif [[ -f "$FLAGS/${STEP_IDS[$i]}.DONE" ]]; then s="done"
        elif [[ $SMOKE == 0 && -f "$LOGS/$(stage_flag "$st").DONE" ]]; then s="done(stage)"
        else s="pending"; fi
        printf '%-26s S%-3s %6s min  %-4s %-12s %s\n' "${STEP_IDS[$i]}" "$st" "${STEP_EST[$i]}" "${STEP_KIND[$i]}" "$s" \
            "${STEP_CMD[$i]}"
    done
    $PY src/run_stage.py eta --mode "$MODE" --from "$FROM" --to "$TO" --print
    exit 0
fi

# ----------------------------------------------------------------------------------------------- self-logging
exec > >(tee -a "$LOGS/run_v1.log") 2>&1

GPU_MON_STARTED=0
cleanup() {
    local rc=$?
    if [[ $GPU_MON_STARTED == 1 ]]; then bash "$HERE/gpu_monitor.sh" stop >/dev/null 2>&1 || true; fi
    if (( rc != 0 )); then echo "[$(ts)] run_v1 exited with rc=$rc (resume: re-run the same command)"; fi
}
trap cleanup EXIT
trap 'echo "[$(ts)] run_v1 interrupted"; exit 130' INT TERM

echo "================================================================================================"
echo "[$(ts)] run_v1 start  mode=$MODE  PLAN=$AICUP_PLAN  folds=$FOLDS  stages=$FROM..$TO  gpu_lock=$GPU_LOCK" \
     " retries=$RETRIES  workers=$WORKERS  host=$(hostname)  PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF"
echo "[$(ts)] disk: $(df -h "$ROOT" | awk 'NR==2 {print $4 " free of " $2}')   RAM: $(free -g | awk '/Mem:/ {print $7 " GB available"}')"

# Shared prerequisites of a smoke run (never rebuilt from a smoke tree)
if [[ $SMOKE == 1 ]]; then
    for f in STAGE_0 STAGE_1 STAGE_1B_THERMAL_V2; do
        if [[ ! -f "$PLAN_MAIN/logs/$f.DONE" ]]; then
            echo "[$(ts)] smoke needs the shared caches of $f (missing $PLAN_MAIN/logs/$f.DONE) - run the full pipeline's"\
                 "stage first"; exit 3
        fi
    done
fi

if bash "$HERE/gpu_monitor.sh" status 2>/dev/null | grep -q '^running'; then
    echo "[$(ts)] gpu_monitor already running -> $LOGS/gpu_monitor.csv (left running at exit)"
elif bash "$HERE/gpu_monitor.sh" start 30 >/dev/null 2>&1; then
    GPU_MON_STARTED=1                # ours: stopped again when run_v1 exits
    echo "[$(ts)] gpu_monitor -> $LOGS/gpu_monitor.csv"
else
    echo "[$(ts)] gpu_monitor not started here (an instance of another PLAN tree holds its lock; see" \
         "$PLAN_MAIN/logs/gpu_monitor.csv)"
fi

lock_held_by_ancestor() {   # is /tmp/aicup_gpu.lock flock'ed by one of our ancestors (outer `flock ... run_v1.sh`)?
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
    echo "[$(ts)] $LOCK_FILE is already held by an ancestor process -> per-step GPU locking off"
    GPU_LOCK=0
fi

gpu_others() {  # "pid:MiB;..." of compute processes holding more than GPU_WAIT_MB MiB (empty: GPU free for us)
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null \
        | awk -F', *' -v lim="$GPU_WAIT_MB" '$2 + 0 > lim { printf "%s:%sMiB;", $1, $2 }' || true
}

gpu_wait() {    # bounded wait until no other process holds > GPU_WAIT_MB MiB (jobs that ignore the shared lock)
    local others t0 now last=0 max_s=$((GPU_WAIT_MAX_MIN * 60))
    others=$(gpu_others)
    [[ -z "$others" ]] && return 0
    t0=$(date +%s)
    echo "[$(ts)]     GPU in use by other processes ($others) -> waiting up to ${GPU_WAIT_MAX_MIN} min"
    while [[ -n "$others" ]]; do
        now=$(date +%s)
        if (( now - t0 >= max_s )); then
            echo "[$(ts)]     GPU still in use after ${GPU_WAIT_MAX_MIN} min ($others) -> starting anyway"
            return 0
        fi
        if (( now - last >= 300 )); then
            last=$now
            echo "[$(ts)]     ... waiting for the GPU ($others)"
        fi
        sleep 15
        others=$(gpu_others)
    done
    echo "[$(ts)]     GPU free after $(( $(date +%s) - t0 )) s"
}

LOCK_FD=""
gpu_acquire() { # per-step exclusive GPU lock held by this shell (children inherit it; AICUP_GPU_LOCK_HELD=1)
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
    local id=${STEP_IDS[$i]} st=${STEP_STAGE[$i]} est=${STEP_EST[$i]} kind=${STEP_KIND[$i]} cmd=${STEP_CMD[$i]}
    local flag="$FLAGS/$id.DONE" log="$STEPLOG/$id.log"
    if [[ -f "$flag" ]]; then echo "[$(ts)] --- $id done -> skip"; return 0; fi
    local locked=0
    [[ $kind == gpu && $GPU_LOCK == 1 ]] && locked=1
    echo "[$(ts)] >>> $id  (S$st, $kind, est ${est} min$( ((locked)) && echo ", $LOCK_FILE"))  log: $log"
    echo "[$(ts)]     \$ $cmd"
    if ((locked)); then gpu_acquire; fi
    local attempt=0 max_att=$((RETRIES + 1)) t0 t1 sec rc=0 t_first
    t_first=$(date +%s)
    while :; do
        attempt=$((attempt + 1))
        if [[ $kind == gpu ]]; then gpu_wait; fi
        { echo "==== [$(ts)] $id :: attempt $attempt/$max_att :: $cmd"; } >> "$log"
        t0=$(date +%s)
        if ( eval "$cmd" ) >> "$log" 2>&1; then rc=0; else rc=$?; fi
        t1=$(date +%s); sec=$((t1 - t0))
        printf '{"name": "run_v1/%s", "sec": %d, "end": "%s", "rc": %d, "attempt": %d, "stage": "%s", "kind": "%s", "est_min": %s, "mode": "%s"}\n' \
            "$id" "$sec" "$(ts)" "$rc" "$attempt" "$st" "$kind" "$est" "$MODE" >> "$LOGS/timing.jsonl"
        (( rc == 0 )) && break
        # not retried: success, usage errors (2), interrupts (SIGINT 130 / SIGTERM 143), or no attempts left
        if (( rc == 2 || rc == 130 || rc == 143 || attempt >= max_att )); then break; fi
        echo "[$(ts)] !!! $id failed (rc=$rc, attempt $attempt/$max_att) after ${sec}s -- last lines:"
        tail -n 15 "$log" | sed 's/^/    | /'
        echo "[$(ts)]     retrying $id in ${RETRY_WAIT}s (the step resumes from its own partial outputs)"
        echo "==== [$(ts)] $id :: attempt $attempt failed rc=$rc -> retry in ${RETRY_WAIT}s" >> "$log"
        sleep "$RETRY_WAIT"
    done
    if ((locked)); then gpu_release; fi
    sec=$(( $(date +%s) - t_first ))
    if (( rc != 0 )); then
        echo "[$(ts)] !!! FAILED $id (rc=$rc, $attempt attempt(s)) after ${sec}s  -- last lines of $log:"
        tail -n 60 "$log" | sed 's/^/    | /'
        write_eta
        echo "[$(ts)] fix the problem and re-run the same command to resume at $id"
        exit "$rc"
    fi
    printf '{"step": "%s", "stage": "%s", "sec": %d, "end": "%s", "est_min": %s, "mode": "%s", "attempts": %d}\n' \
        "$id" "$st" "$sec" "$(ts)" "$est" "$MODE" "$attempt" > "$flag"
    echo "[$(ts)] <<< $id ok  $(printf '%dh%02dm%02ds' $((sec / 3600)) $((sec % 3600 / 60)) $((sec % 60)))$( \
        ((attempt > 1)) && echo "  ($attempt attempts)")"
    write_eta
}

finish_stage() {   # after the last step of a stage: stage DONE flag (smoke: written here; full: must exist)
    local st=$1 f
    f=$(stage_flag "$st")
    if [[ $SMOKE == 1 || $st == V ]]; then
        printf '{"time": "%s", "by": "run_v1.sh", "mode": "%s", "folds": "%s"}\n' "$(ts)" "$MODE" "$FOLDS" \
            > "$LOGS/$f.DONE"
    elif [[ ! -f "$LOGS/$f.DONE" ]]; then
        echo "[$(ts)] !!! all steps of stage $st succeeded but $LOGS/$f.DONE was not written by the stage scripts" \
             "(an output is incomplete - see the stage logs in $STEPLOG)"
        exit 4
    fi
    echo "[$(ts)] === stage $st complete ($f)"
}

write_eta
n=${#STEP_IDS[@]}
for ((i = 0; i < n; i++)); do
    st=${STEP_STAGE[$i]}
    in_range "$st" || continue
    if [[ $SMOKE == 0 && -f "$LOGS/$(stage_flag "$st").DONE" && $st != V ]]; then
        if [[ $i -eq 0 || ${STEP_STAGE[$((i - 1))]} != "$st" ]]; then
            echo "[$(ts)] --- stage $st already complete ($LOGS/$(stage_flag "$st").DONE) -> skip"
        fi
        continue
    fi
    run_step "$i"
    if [[ $((i + 1)) -eq $n || ${STEP_STAGE[$((i + 1))]} != "$st" ]]; then finish_stage "$st"; fi
done
write_eta
echo "[$(ts)] run_v1 finished  mode=$MODE  PLAN=$AICUP_PLAN"
if [[ -d "$AICUP_PLAN/submissions" ]]; then ls -la "$AICUP_PLAN/submissions" | sed 's/^/    /'; fi
