#!/usr/bin/env bash
# plan_v2 end-to-end pipeline (SCHEMAS_V2.md section 10): Stage 0 setup / strict folds -> Stage 1 IR caches +
# thermal_v3 -> Stage 2 IR detectors (round 1, pseudo-labels, round 2, candidates) -> Stage 3 IR classifier v3 ->
# Stage 4 reasons -> Stage 5 decision / guard / submissions / audit / report -> verification.
#
#   cd ~/aicup/plan_v2 && nohup bash src/run_v2.sh > /dev/null 2>&1 &     # full run (self-logging, see below)
#   bash src/run_v2.sh --to 1              # Stage 0 + 1 only (~15 min CPU): read the Stage-1 gates first
#   bash src/run_v2.sh --smoke             # smoke run -> ~/aicup/plan_v2_smoke (needs the main tree's stages 0-1)
#   bash src/run_v2.sh --dry-run           # plan + done/pending + ETA, runs nothing
#   bash src/run_v2.sh --from 3            # start at Stage 3;   --only 2: just Stage 2;   --to 4: stop after Stage 4
#
# Options:
#   --smoke            AICUP_SMOKE=1, AICUP_PLAN=$ROOT/plan_v2_smoke (or --plan DIR); smoke folds / budgets of v2.yaml.
#                      Refuses to write into plan_v2, refuses `--schedule full`, requires
#                      plan_v2/logs/{STAGE_0,STAGE_1}.DONE (stages 0 and 1 are shared and never run from a smoke tree).
#   --plan DIR         output tree (default: $ROOT/plan_v2, smoke: $ROOT/plan_v2_smoke)
#   --folds 0,1,..     folds of the per-fold steps (default: all folds of v2.yaml, smoke: smoke_folds).  Smoke: also
#                      exported as smoke_folds (AICUP_V2_SET).  Full: a fold SUBSET runs only the per-fold steps (ids
#                      *_f<k>) and stops before the first pending aggregate step - an aggregate built from some of the
#                      folds would be flagged done and silently reused by the later full run.  Re-run without --folds
#                      to continue (finished per-fold steps are skipped).
#   --from S / --to S / --only S   S in {0,1,2,3,4,5,V}
#   --force            only with --only S: clears that stage's step flags and its STAGE flag so that the stage runs
#                      again.  For the cheap shared stages (S0_setup, S1_cache) `--force` is also passed to the script
#                      (rebuild), and with --only 1 the Stage-1 thermal products (cache/thermal_v3_*, diagnostics/
#                      thermal_v3_validation.*, ir_detrend_validation.json, vis_detrend_vs_v1/) are removed first so
#                      that S1_thermal re-validates the rebuilt caches; the scripts of stages 2-5 keep their own
#                      resumable outputs (delete those by hand to recompute them - retraining is never triggered
#                      implicitly).
#   --schedule NAME    reduced | full: exports AICUP_V2_SCHEDULE (default: `schedule:` of v2.yaml = reduced, ~17.9 h;
#                      full = faithful PLAN schedule, ~48 h).  The step list follows the schedule (VLM retrain steps,
#                      test adapters) and so do the time estimates.
#   --no-gpu-lock      do NOT take /tmp/aicup_gpu.lock per GPU step.  Default: every GPU step runs while holding the
#                      shared GPU lock; if an ancestor process already holds it (`flock /tmp/aicup_gpu.lock bash
#                      run_v2.sh`) the per-step locking is switched off automatically (no self-deadlock).
#   --retries N        re-run a failed step up to N more times after RETRY_WAIT s (default: run.retries of v2.yaml:
#                      full 2, smoke 1).  Exit codes 2 (usage), 3 (Stage-1 hard gate), 130 / 143 (interrupt) are never
#                      retried, and neither is V_check (deterministic).  Every step is resumable, so a retry
#                      continues the work.
#   --workers N        CPU workers of the CPU-parallel steps (default: run.workers of v2.yaml, smoke 8)
#   --dry-run          print the registry / status / ETA and exit
#
# Resumability: every step writes <PLAN>/logs/run_v2/<step>.DONE (json: sec, end) after it succeeded and is skipped
# afterwards; the stage scripts additionally resume their own sub-steps.  In a FULL run a stage whose STAGE_N.DONE
# exists (written by the stage scripts after a complete run; stages 0 / 1: in $ROOT/plan_v2/logs) is skipped
# entirely; after the last step of a stage the driver checks that the stage wrote it (smoke runs and the V stage:
# written here).
# Logging: step events -> stdout + <PLAN>/logs/run_v2.log (self-tee; do not add another `| tee` to the same file),
# full output of each step -> <PLAN>/logs/run_v2_steps/<step>.log, one json line per attempt -> <PLAN>/logs/
# timing.jsonl, plan -> <PLAN>/logs/run_v2_plan.tsv, remaining time -> <PLAN>/logs/ETA.txt.
# GPU: steps run strictly sequentially.  AICUP_GPU_LOCK_HELD=1 is exported (V.require_gpu_lock); the lock is taken
# here per GPU step.  CPU steps run with CUDA_VISIBLE_DEVICES="" (rule R10).  PYTHONDONTWRITEBYTECODE=1 is exported
# (rule R9: nothing may be written into plan_v1, not even bytecode).  plan_v1 is only ever read.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLAN_MAIN="$(dirname "$HERE")"                 # plan_v2 code tree (src, configs, tests)
ROOT="${AICUP_ROOT:-$(dirname "$PLAN_MAIN")}"  # ~/aicup
V2_MAIN="$ROOT/plan_v2"                        # owner of the shared stage 0 / 1 products (= PLAN_MAIN on biglaptop)
V1_SRC="${AICUP_V1_SRC:-$(dirname "$PLAN_MAIN")/plan_v1/src}"

SMOKE=0; PLAN_DIR=""; FOLDS=""; FROM="0"; TO="V"; ONLY=""; GPU_LOCK=1; WORKERS=""; DRY=0; RETRIES=""
FORCE=0; SCHEDULE=""
need_arg() { if [[ $# -lt 2 ]]; then echo "run_v2: $1 needs a value" >&2; exit 2; fi; }
while [[ $# -gt 0 ]]; do
    case "$1" in
        --smoke) SMOKE=1 ;;
        --plan) need_arg "$@"; PLAN_DIR="$2"; shift ;;
        --folds) need_arg "$@"; FOLDS="$2"; shift ;;
        --from) need_arg "$@"; FROM="$2"; shift ;;
        --to) need_arg "$@"; TO="$2"; shift ;;
        --only) need_arg "$@"; FROM="$2"; TO="$2"; ONLY="$2"; shift ;;
        --force) FORCE=1 ;;
        --schedule) need_arg "$@"; SCHEDULE="$2"; shift ;;
        --gpu-lock) GPU_LOCK=1 ;;
        --no-gpu-lock) GPU_LOCK=0 ;;
        --retries) need_arg "$@"; RETRIES="$2"; shift ;;
        --workers) need_arg "$@"; WORKERS="$2"; shift ;;
        --dry-run) DRY=1 ;;
        -h|--help) sed -n '2,/^set -euo pipefail/p' "${BASH_SOURCE[0]}" | sed '$d'; exit 0 ;;
        *) echo "run_v2: unknown argument $1" >&2; exit 2 ;;
    esac
    shift
done

norm_stage() {  # canonical stage token (0..5, V); exits 2 on anything else
    case "$1" in
        0|1|2|3|4|5) echo "$1" ;;
        V|v|verify) echo V ;;
        *) echo "run_v2: bad stage token $1 (use 0 1 2 3 4 5 V)" >&2; exit 2 ;;
    esac
}
FROM="$(norm_stage "$FROM")" || exit 2
TO="$(norm_stage "$TO")" || exit 2
if [[ -n "$ONLY" ]]; then ONLY="$FROM"; fi
if [[ -n "$FOLDS" && ! "$FOLDS" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "run_v2: --folds must be a comma-separated list of fold ids, e.g. 0,1 (got $FOLDS)" >&2; exit 2
fi
for _n in "$RETRIES" "$WORKERS"; do
    if [[ -n "$_n" && ! "$_n" =~ ^[0-9]+$ ]]; then
        echo "run_v2: --retries / --workers need a non-negative integer (got $_n)" >&2; exit 2
    fi
done

# ----------------------------------------------------------------------------------------------- environment
if [[ -n "$SCHEDULE" ]]; then
    case "$SCHEDULE" in
        reduced|full) export AICUP_V2_SCHEDULE="$SCHEDULE" ;;
        *) echo "run_v2: --schedule must be reduced or full (got $SCHEDULE)" >&2; exit 2 ;;
    esac
fi
if [[ $SMOKE == 1 && "${AICUP_V2_SCHEDULE:-reduced}" != "reduced" ]]; then
    echo "run_v2: --smoke supports only the reduced schedule (got ${AICUP_V2_SCHEDULE})" >&2; exit 2
fi
if [[ $FORCE == 1 && -z "$ONLY" ]]; then
    echo "run_v2: --force must be combined with --only S (it clears the flags of exactly one stage)" >&2; exit 2
fi
export AICUP_ROOT="$ROOT"
if [[ $SMOKE == 1 ]]; then
    export AICUP_SMOKE=1
    export AICUP_PLAN="${PLAN_DIR:-$ROOT/plan_v2_smoke}"
    MODE=smoke
else
    export AICUP_SMOKE=0
    export AICUP_PLAN="${PLAN_DIR:-$V2_MAIN}"
    MODE=full
fi
if [[ $SMOKE == 1 && "$(realpath -m "$AICUP_PLAN")" == "$(realpath -m "$V2_MAIN")" ]]; then
    echo "run_v2: refusing to write smoke outputs into $V2_MAIN" >&2; exit 2
fi
if [[ "$(realpath -m "$AICUP_PLAN")" == "$(realpath -m "$ROOT/plan_v1")" ]]; then
    echo "run_v2: refusing to use the read-only plan_v1 tree as output tree" >&2; exit 2
fi
if [[ ! -d "$V1_SRC" ]]; then
    echo "run_v2: v1 sources not found at $V1_SRC (set AICUP_V1_SRC)" >&2; exit 2
fi
export AICUP_GPU_LOCK_HELD=1        # GPU scripts check it (V.require_gpu_lock); the lock is taken here per GPU step
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
LOGS="$AICUP_PLAN/logs"
FLAGS="$LOGS/run_v2"
STEPLOG="$LOGS/run_v2_steps"
PLAN_TSV="$LOGS/run_v2_plan.tsv"
mkdir -p "$LOGS" "$FLAGS" "$STEPLOG"
cd "$PLAN_MAIN"
if [[ ! -f "$ROOT/.venv/bin/activate" ]]; then
    echo "run_v2: $ROOT/.venv/bin/activate not found (run on the training machine: ssh biglaptop)" >&2; exit 2
fi
# shellcheck disable=SC1091
source "$ROOT/.venv/bin/activate"
PY="python -B"

ts() { date '+%Y-%m-%d %H:%M:%S'; }

if [[ $SMOKE == 1 && -n "$FOLDS" ]]; then      # the stage scripts read the smoke folds from the config
    AICUP_V2_SET="$(FOLDS="$FOLDS" $PY -c 'import json, os
d = json.loads(os.environ.get("AICUP_V2_SET") or "{}")
d["smoke_folds"] = [int(x) for x in os.environ["FOLDS"].split(",") if x.strip()]
print(json.dumps(d))')" || { echo "run_v2: bad --folds $FOLDS or AICUP_V2_SET" >&2; exit 2; }
    export AICUP_V2_SET
fi

# cfg-driven plan variables (schedule, VLM mode / adapters, folds, driver defaults, schedule-dependent estimates)
if ! PV_OUT="$($PY src/v2_run_stage.py plan-vars)"; then
    echo "run_v2: could not read the plan variables (python src/v2_run_stage.py plan-vars failed)" >&2; exit 2
fi
eval "$PV_OUT"
LOCK_FILE="$PV_GPU_LOCK"
FOLDS_DEFAULT="$PV_FOLDS"
FOLDS="${FOLDS:-$FOLDS_DEFAULT}"
for _k in ${FOLDS//,/ }; do
    if (( _k >= PV_N_FOLDS )); then
        echo "run_v2: --folds $FOLDS: fold $_k does not exist (n_folds = $PV_N_FOLDS)" >&2; exit 2
    fi
done
# Full run on a fold SUBSET: only per-fold steps may run (see --folds above)
PARTIAL_FOLDS=0
if [[ $SMOKE == 0 ]]; then
    for _k in ${FOLDS_DEFAULT//,/ }; do
        if [[ ",$FOLDS," != *",$_k,"* ]]; then PARTIAL_FOLDS=1; fi
    done
fi
is_fold_step() { [[ "$1" =~ _f[0-9]+$ ]]; }
blocked_by_partial() {   # ID STAGE: an aggregate step of stages 2..V in a full run restricted to a fold subset
    [[ $PARTIAL_FOLDS == 1 && $2 != 0 && $2 != 1 ]] && ! is_fold_step "$1"
}
if [[ $SMOKE == 1 ]]; then WORKERS="${WORKERS:-8}"; else WORKERS="${WORKERS:-$PV_WORKERS}"; fi
RETRIES="${RETRIES:-$PV_RETRIES}"
RETRY_WAIT="${RETRY_WAIT:-$PV_RETRY_WAIT}"
GPU_WAIT_MAX_MIN="${GPU_WAIT_MAX_MIN:-$PV_GPU_WAIT_MAX_MIN}"
GPU_WAIT_MB="${GPU_WAIT_MB:-$PV_GPU_WAIT_MB}"
IFS=',' read -r -a FOLD_ARR <<< "$FOLDS"
read -r -a ADAPTERS <<< "$PV_TEST_ADAPTERS"
BRANCHES=(seg obb obbg)

stage_ord() {   # pipeline order of a stage token
    case "$1" in
        0) echo 0 ;; 1) echo 1 ;; 2) echo 2 ;; 3) echo 3 ;; 4) echo 4 ;; 5) echo 5 ;;
        V|v|verify) echo 6 ;; *) echo "run_v2: bad stage token $1 (use 0 1 2 3 4 5 V)" >&2; exit 2 ;;
    esac
}
FROM_ORD=$(stage_ord "$FROM"); TO_ORD=$(stage_ord "$TO")
in_range() { local o; o=$(stage_ord "$1"); (( o >= FROM_ORD && o <= TO_ORD )); }

# Stage 0 / 1 produce SHARED products (strict folds, inherited links, IR caches, thermal_v3): they only ever run in
# the main tree, never in a smoke tree or a foreign --plan tree.
REG_SHARED=0
if [[ $SMOKE == 0 && "$(realpath -m "$AICUP_PLAN")" == "$(realpath -m "$V2_MAIN")" ]]; then REG_SHARED=1; fi
FORCE_ARG=""
if [[ $FORCE == 1 ]]; then FORCE_ARG="--force"; fi

# ----------------------------------------------------------------------------------------------- step registry
# add ID STAGE EST_FULL_MIN EST_SMOKE_MIN KIND(cpu|gpu) CMD...
# Estimates (minutes) derive from the measured v1 timings quoted in v2.yaml (RTX 5090 Laptop 24 GB): IR seg 91-95
# s/epoch and obb 67 s/epoch on 1511 images, x1.08 (round-1 set) / x1.45 (round-2 set) + ~1.5 min start-up; the
# schedule-dependent ones (detector epochs, Stage-3 profile, VLM adapters, fill cap) come from `plan-vars`.
# Reduced schedule, 5 folds: S0 3 + S1 12 + S2 701 + S3 223 + S4 70 + S5 61 + V 1 = ~1071 min = ~17.9 h.
STEP_IDS=(); STEP_STAGE=(); STEP_EST=(); STEP_KIND=(); STEP_CMD=()
add() {
    local id=$1 st=$2 ef=$3 es=$4 kind=$5
    shift 5
    STEP_IDS+=("$id"); STEP_STAGE+=("$st"); STEP_KIND+=("$kind")
    if [[ $SMOKE == 1 ]]; then STEP_EST+=("$es"); else STEP_EST+=("$ef"); fi
    STEP_CMD+=("$(printf '%q ' "$@" | sed 's/\\,/,/g')")      # commas need no quoting (readability)
}

declare -A EST_R1=([seg]=$PV_EST_R1_seg [obb]=$PV_EST_R1_obb [obbg]=$PV_EST_R1_obbg)
declare -A EST_R2=([seg]=$PV_EST_R2_seg [obb]=$PV_EST_R2_obb [obbg]=$PV_EST_R2_obbg)

if [[ $REG_SHARED == 1 ]]; then
    add S0_setup 0 3 0 cpu $PY src/s0v2_setup.py $FORCE_ARG
    add S1_cache 1 4 0 cpu $PY src/s1v2_cache.py --workers "$WORKERS" $FORCE_ARG
    add S1_thermal 1 8 0 cpu $PY src/s1v2_thermal.py --workers "$WORKERS"
fi

# Stage 2, round 1 (strict folds, no test data): per fold data -> 3 detectors, each followed by its OOF inference
for k in "${FOLD_ARR[@]}"; do
    add "S2_r1_data_f$k" 2 0.7 0.1 cpu $PY src/s2v2_data.py --round 1 --folds "$k" --workers "$WORKERS"
    for B in "${BRANCHES[@]}"; do
        add "S2_r1_train_${B}_f$k" 2 "${EST_R1[$B]}" 0.9 gpu \
            $PY src/s2v2_detect.py --round 1 --branch "$B" --folds "$k" --steps train
        add "S2_r1_oof_${B}_f$k" 2 0.5 0.3 gpu \
            $PY src/s2v2_detect.py --round 1 --branch "$B" --folds "$k" --steps infer_oof
    done
done
for k in "${FOLD_ARR[@]}"; do
    for B in "${BRANCHES[@]}"; do
        add "S2_r1_test_${B}_f$k" 2 0.6 0.1 gpu \
            $PY src/s2v2_detect.py --round 1 --branch "$B" --folds "$k" --steps infer_test
    done
done
add S2_r1_cands 2 3 0.2 cpu $PY src/s2v2_candidates.py --round 1 --mods IR --which oof,test --views orig --steps fuse
add S2_pseudo 2 0.5 0.1 cpu $PY src/s2v2_pseudo.py

# Stage 2, round 2 (self-training; ~0.2 min per train step when pseudo_labels_ir/summary.json says r2_skip)
for k in "${FOLD_ARR[@]}"; do
    add "S2_r2_data_f$k" 2 0.7 0.1 cpu $PY src/s2v2_data.py --round 2 --folds "$k"
    for B in "${BRANCHES[@]}"; do
        add "S2_r2_train_${B}_f$k" 2 "${EST_R2[$B]}" 0.7 gpu \
            $PY src/s2v2_detect.py --round 2 --branch "$B" --folds "$k" --steps train
        add "S2_r2_oof_${B}_f$k" 2 1.0 0.3 gpu \
            $PY src/s2v2_detect.py --round 2 --branch "$B" --folds "$k" --steps infer_oof,infer_agc
    done
done
for k in "${FOLD_ARR[@]}"; do
    for B in "${BRANCHES[@]}"; do
        add "S2_r2_test_${B}_f$k" 2 0.6 0.1 gpu \
            $PY src/s2v2_detect.py --round 2 --branch "$B" --folds "$k" --steps infer_test
    done
done
add S2_r2_merge 2 0.3 0.1 cpu $PY src/s2v2_detect.py --round 2 --folds ALL --steps merge
add S2_corner_study 2 6 0.2 cpu $PY src/s2v2_candidates.py --round 2 --mods EO,IR --steps study
add S2_cands 2 2 0.1 cpu \
    $PY src/s2v2_candidates.py --round 2 --mods EO,IR --which oof,test --views orig,agc --steps fuse
add S2_report 2 1.5 0.1 cpu $PY src/s2v2_candidates.py --round 2 --steps report

# Stage 3: crops -> per fold 2 classifiers, then that fold's predictions -> assembly / calibration / ablation
add S3_crops 3 8 4.7 cpu $PY src/s3v2_crops.py --workers "$WORKERS"
for k in "${FOLD_ARR[@]}"; do
    add "S3_train_convnext_f$k" 3 "$PV_EST_S3_convnext" 0.8 gpu $PY src/s3v2_train.py --folds "$k" --archs convnext
    add "S3_train_swin_f$k" 3 "$PV_EST_S3_swin" 0.6 gpu $PY src/s3v2_train.py --folds "$k" --archs swin
    add "S3_predict_f$k" 3 18 9 gpu $PY src/s3v2_infer.py --steps predict --folds "$k"
done
add S3_assemble 3 5 0.2 cpu $PY src/s3v2_infer.py --steps assemble,ablation

# Stage 4: features -> cause classifier -> VLM (plan, [retrain mode: strict-fold adapters], test adapters) -> MBR
add S4_features 4 1.5 0.4 cpu $PY src/s4v2_features.py
add S4_clf 4 3 0.1 cpu $PY src/s4v2_clf.py
add S4_vlm_plan 4 0.3 0.1 cpu $PY src/s4v2_vlm.py --steps plan
if [[ "$PV_VLM_MODE" == "retrain" ]]; then
    for k in "${FOLD_ARR[@]}"; do
        add "S4_vlm_train_f$k" 4 30 0 gpu $PY src/s4v2_vlm.py --steps train --fold "$k"
    done
fi
for j in "${ADAPTERS[@]}"; do
    add "S4_vlm_a$j" 4 "$PV_EST_VLM_A" 2.1 gpu $PY src/s4v2_vlm.py --steps infer --adapter "$j"
done
add S4_vlm_merge 4 0.3 0.1 cpu $PY src/s4v2_vlm.py --steps merge
add S4_mbr 4 0.5 0.1 cpu $PY src/s4v2_mbr.py

# Stage 5: OOF search -> submission plan (guard, count guard, ladder) -> VLM fill -> write -> audit -> report
add S5_search 5 35 1.1 cpu $PY src/s5v2_search.py --workers "$WORKERS"
add S5_plan 5 3 0.1 cpu $PY src/s5v2_submit.py --steps plan
add S5_fill 5 "$PV_EST_FILL" 0.3 gpu $PY src/s4v2_vlm.py --steps fill
add S5_submit 5 1 0.1 cpu $PY src/s5v2_submit.py --steps write
add S5_audit 5 1 0.1 cpu $PY src/s5v2_audit.py
add S5_report 5 2 0.1 cpu $PY src/s5v2_report.py

# Verification of the v2 contract on the produced tables / submissions + plan_v1 isolation
add V_check V 1 0.1 cpu $PY src/v2_run_stage.py check

# stage token -> DONE flag (stages 0-5: written by the stage scripts in a complete FULL run)
stage_flag() {
    case "$1" in
        0) echo STAGE_0 ;; 1) echo STAGE_1 ;; 2) echo STAGE_2 ;; 3) echo STAGE_3 ;; 4) echo STAGE_4 ;;
        5) echo STAGE_5 ;; V) echo STAGE_V2_CHECK ;;
    esac
}
stage_flag_file() {   # stages 0 / 1 are shared: their flags live in the main tree
    case "$1" in
        0|1) echo "$V2_MAIN/logs/$(stage_flag "$1").DONE" ;;
        *) echo "$LOGS/$(stage_flag "$1").DONE" ;;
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

write_eta() { $PY src/v2_run_stage.py eta --mode "$MODE" --from "$FROM" --to "$TO" >/dev/null 2>&1 || true; }

# ----------------------------------------------------------------------------------------------- dry run
write_plan
if [[ $DRY == 1 ]]; then
    echo "run_v2 plan  mode=$MODE  schedule=$PV_SCHEDULE (r2 $PV_R2_MODE, vlm $PV_VLM_MODE, adapters" \
         "${ADAPTERS[*]})  PLAN=$AICUP_PLAN  folds=$FOLDS  stages=$FROM..$TO  workers=$WORKERS  retries=$RETRIES"
    for i in "${!STEP_IDS[@]}"; do
        st=${STEP_STAGE[$i]}
        if ! in_range "$st"; then s="out-of-range"
        elif [[ $FORCE == 1 ]]; then s="pending(force)"
        elif [[ -f "$FLAGS/${STEP_IDS[$i]}.DONE" ]]; then s="done"
        elif [[ $SMOKE == 0 && $st != V && -f "$(stage_flag_file "$st")" ]]; then s="done(stage)"
        elif blocked_by_partial "${STEP_IDS[$i]}" "$st"; then s="needs-all-folds"
        else s="pending"; fi
        printf '%-24s S%-2s %6s min  %-4s %-14s %s\n' "${STEP_IDS[$i]}" "$st" "${STEP_EST[$i]}" "${STEP_KIND[$i]}" \
            "$s" "${STEP_CMD[$i]}"
    done
    if [[ $REG_SHARED == 0 ]]; then
        for f in STAGE_0 STAGE_1; do
            if [[ ! -f "$V2_MAIN/logs/$f.DONE" ]]; then
                echo "NOTE: $V2_MAIN/logs/$f.DONE is missing - this tree needs the main tree's stages 0-1 first" \
                     "(bash src/run_v2.sh --to 1)"
            fi
        done
    fi
    if [[ $PARTIAL_FOLDS == 1 ]]; then
        echo "NOTE: --folds $FOLDS is a subset of $FOLDS_DEFAULT: the run stops before the first pending" \
             "'needs-all-folds' step (re-run without --folds to continue)"
    fi
    $PY src/v2_run_stage.py eta --mode "$MODE" --from "$FROM" --to "$TO" --print
    exit 0
fi

# ----------------------------------------------------------------------------------------------- self-logging
exec > >(tee -a "$LOGS/run_v2.log") 2>&1

GPU_MON_STARTED=0
cleanup() {
    local rc=$?
    if [[ $GPU_MON_STARTED == 1 ]]; then bash "$V1_SRC/gpu_monitor.sh" stop >/dev/null 2>&1 || true; fi
    if (( rc != 0 )); then echo "[$(ts)] run_v2 exited with rc=$rc (resume: re-run the same command)"; fi
}
trap cleanup EXIT
trap 'echo "[$(ts)] run_v2 interrupted"; exit 130' INT TERM

echo "================================================================================================"
echo "[$(ts)] run_v2 start  mode=$MODE  schedule=$PV_SCHEDULE  PLAN=$AICUP_PLAN  folds=$FOLDS  stages=$FROM..$TO" \
     " gpu_lock=$GPU_LOCK  retries=$RETRIES  workers=$WORKERS  force=$FORCE  host=$(hostname)" \
     " PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF"
echo "[$(ts)] disk: $(df -h "$ROOT" | awk 'NR==2 {print $4 " free of " $2}')   RAM: $(free -g | awk '/Mem:/ {print $7 " GB available"}')"

# Shared prerequisites of a smoke / foreign tree (never rebuilt from there)
if [[ $REG_SHARED == 0 ]]; then
    for f in STAGE_0 STAGE_1; do
        if [[ ! -f "$V2_MAIN/logs/$f.DONE" ]]; then
            echo "[$(ts)] this run needs the shared products of $f (missing $V2_MAIN/logs/$f.DONE) - run" \
                 "\`bash src/run_v2.sh --to 1\` in the main tree first"
            exit 3
        fi
    done
fi

# --force (with --only): forget that the stage ran
if [[ $FORCE == 1 ]]; then
    n_cleared=0
    for i in "${!STEP_IDS[@]}"; do
        if in_range "${STEP_STAGE[$i]}" && [[ -f "$FLAGS/${STEP_IDS[$i]}.DONE" ]]; then
            rm -f "$FLAGS/${STEP_IDS[$i]}.DONE"; n_cleared=$((n_cleared + 1))
        fi
    done
    ONLY_TOKEN=$ONLY
    sf="$(stage_flag_file "$ONLY_TOKEN")"
    if [[ $REG_SHARED == 0 && ( $ONLY_TOKEN == 0 || $ONLY_TOKEN == 1 ) ]]; then
        echo "[$(ts)] --force --only $ONLY: stages 0 / 1 are not part of this tree's plan - nothing cleared"
    else
        if [[ -f "$sf" ]]; then rm -f "$sf"; echo "[$(ts)] --force: removed $sf"; fi
        echo "[$(ts)] --force: cleared $n_cleared step flag(s) of stage $ONLY"
        if [[ $ONLY_TOKEN == 1 ]]; then
            # s1v2_thermal.py has no --force (section 5.1): drop its products so that the features, the ECDF
            # references and the HARD gates are recomputed on the caches S1_cache --force is about to rebuild.
            for f in "$V2_MAIN/cache/thermal_v3_train_gt.parquet" "$V2_MAIN/cache/thermal_v3_test_ref.parquet" \
                     "$V2_MAIN/cache/thermal_v3_ecdf.json" "$V2_MAIN/diagnostics/thermal_v3_validation.json" \
                     "$V2_MAIN/diagnostics/thermal_v3_validation.md" "$V2_MAIN/diagnostics/ir_detrend_validation.json"; do
                if [[ -e "$f" ]]; then rm -f -- "$f"; echo "[$(ts)] --force: removed $f"; fi
            done
            if [[ -d "$V2_MAIN/diagnostics/vis_detrend_vs_v1" ]]; then
                rm -rf -- "$V2_MAIN/diagnostics/vis_detrend_vs_v1"
                echo "[$(ts)] --force: removed $V2_MAIN/diagnostics/vis_detrend_vs_v1/"
            fi
        fi
    fi
fi

n_gpu_pending=0
for i in "${!STEP_IDS[@]}"; do
    if in_range "${STEP_STAGE[$i]}" && [[ ${STEP_KIND[$i]} == gpu && ! -f "$FLAGS/${STEP_IDS[$i]}.DONE" ]]; then
        n_gpu_pending=$((n_gpu_pending + 1))
    fi
done
if (( n_gpu_pending == 0 )); then
    echo "[$(ts)] no pending GPU step in range -> gpu_monitor not started"
elif bash "$V1_SRC/gpu_monitor.sh" status 2>/dev/null | grep -q '^running'; then
    echo "[$(ts)] gpu_monitor already running -> $LOGS/gpu_monitor.csv (left running at exit)"
elif bash "$V1_SRC/gpu_monitor.sh" start 30 >/dev/null 2>&1; then
    GPU_MON_STARTED=1                # ours: stopped again when run_v2 exits
    echo "[$(ts)] gpu_monitor -> $LOGS/gpu_monitor.csv"
else
    echo "[$(ts)] gpu_monitor not started here (an instance of another PLAN tree holds its lock)"
fi

lock_held_by_ancestor() {   # is the GPU lock flock'ed by one of our ancestors (outer `flock ... run_v2.sh`)?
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
    if [[ $st == V ]]; then max_att=1; fi          # the check is deterministic: a FAIL is not a transient error
    t_first=$(date +%s)
    while :; do
        attempt=$((attempt + 1))
        if [[ $kind == gpu ]]; then gpu_wait; fi
        { echo "==== [$(ts)] $id :: attempt $attempt/$max_att :: $cmd"; } >> "$log"
        t0=$(date +%s)
        if [[ $kind == gpu ]]; then
            if ( eval "$cmd" ) >> "$log" 2>&1; then rc=0; else rc=$?; fi
        else                         # rule R10: CPU steps never see the GPU
            if ( export CUDA_VISIBLE_DEVICES=""; eval "$cmd" ) >> "$log" 2>&1; then rc=0; else rc=$?; fi
        fi
        t1=$(date +%s); sec=$((t1 - t0))
        printf '{"name": "run_v2/%s", "sec": %d, "end": "%s", "rc": %d, "attempt": %d, "stage": "%s", "kind": "%s", "est_min": %s, "mode": "%s"}\n' \
            "$id" "$sec" "$(ts)" "$rc" "$attempt" "$st" "$kind" "$est" "$MODE" >> "$LOGS/timing.jsonl"
        (( rc == 0 )) && break
        # not retried: usage errors (2), hard gates (3), interrupts (SIGINT 130 / SIGTERM 143), or no attempts left
        if (( rc == 2 || rc == 3 || rc == 130 || rc == 143 || attempt >= max_att )); then break; fi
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
        if (( rc == 3 )); then
            echo "[$(ts)] rc=3 = a HARD gate failed (Stage 1: read diagnostics/thermal_v3_validation.json and" \
                 "ir_detrend_validation.json, adjust configs/v2.yaml, then: bash src/run_v2.sh --only $st --force)"
        else
            echo "[$(ts)] fix the problem and re-run the same command to resume at $id"
        fi
        exit "$rc"
    fi
    # atomic (tmp + mv): a flag file that exists is always complete - `-f flag` is the only resume test
    printf '{"step": "%s", "stage": "%s", "sec": %d, "end": "%s", "est_min": %s, "mode": "%s", "attempts": %d}\n' \
        "$id" "$st" "$sec" "$(ts)" "$est" "$MODE" "$attempt" > "$flag.tmp.$$"
    mv -f "$flag.tmp.$$" "$flag"
    echo "[$(ts)] <<< $id ok  $(printf '%dh%02dm%02ds' $((sec / 3600)) $((sec % 3600 / 60)) $((sec % 60)))$( \
        ((attempt > 1)) && echo "  ($attempt attempts)")"
    write_eta
}

finish_stage() {   # after the last step of a stage: stage DONE flag (smoke / V: written here; full: must exist)
    local st=$1 f
    f="$(stage_flag_file "$st")"
    if [[ $SMOKE == 1 || $st == V ]]; then
        printf '{"time": "%s", "by": "run_v2.sh", "mode": "%s", "folds": "%s", "schedule": "%s"}\n' "$(ts)" "$MODE" \
            "$FOLDS" "$PV_SCHEDULE" > "$f.tmp.$$"
        mv -f "$f.tmp.$$" "$f"
    elif [[ ! -f "$f" ]]; then
        echo "[$(ts)] !!! all steps of stage $st succeeded but $f was not written by the stage scripts" \
             "(an output is incomplete - see the stage logs in $STEPLOG)"
        exit 4
    fi
    echo "[$(ts)] === stage $st complete ($(basename "$f" .DONE))"
}

write_eta
n=${#STEP_IDS[@]}
for ((i = 0; i < n; i++)); do
    st=${STEP_STAGE[$i]}
    in_range "$st" || continue
    if [[ $SMOKE == 0 && $st != V && -f "$(stage_flag_file "$st")" ]]; then
        if [[ $i -eq 0 || ${STEP_STAGE[$((i - 1))]} != "$st" ]]; then
            echo "[$(ts)] --- stage $st already complete ($(stage_flag_file "$st")) -> skip"
        fi
        continue
    fi
    if [[ ! -f "$FLAGS/${STEP_IDS[$i]}.DONE" ]] && blocked_by_partial "${STEP_IDS[$i]}" "$st"; then
        echo "[$(ts)] === --folds $FOLDS is a subset of $FOLDS_DEFAULT: stopping before ${STEP_IDS[$i]}, which needs" \
             "every fold. Re-run without --folds to continue (finished per-fold steps are skipped)."
        write_eta
        exit 0
    fi
    run_step "$i"
    if [[ $((i + 1)) -eq $n || ${STEP_STAGE[$((i + 1))]} != "$st" ]]; then finish_stage "$st"; fi
done
write_eta
echo "[$(ts)] run_v2 finished  mode=$MODE  PLAN=$AICUP_PLAN  stages=$FROM..$TO"
if (( TO_ORD >= 5 )) && [[ -d "$AICUP_PLAN/submissions" ]]; then ls -la "$AICUP_PLAN/submissions" | sed 's/^/    /'; fi
