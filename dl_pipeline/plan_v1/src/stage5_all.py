# -*- coding: utf-8 -*-
"""Stage 5 driver (PLAN.md 四, Stage 5): OOF calibration -> three submissions -> diagnostic report. CPU only.

    python src/stage5_all.py                                 # full stage, resumable
    python src/stage5_all.py --steps submit,report           # only some sub-stages
    python src/stage5_all.py --force                         # redo everything (search restarts from scratch)
    AICUP_SMOKE=1 AICUP_PLAN=$HOME/aicup/plan_v1_smoke_s5 python src/stage5_all.py --workers 8   # smoke (folds 0,1)

Sub-stages (each also runnable on its own, see the module docstrings):
    search   python src/stage5_search.py [--folds 0,1,2,3,4]
                 [--steps search,refine,select,reason,rescue,ablate,variants,final]
             -> configs/stage5_{best,conservative,cliff_safe}_params.json, diagnostics/stage5_search.json,
                oof/stage5_{pred,pred_meta,image_stats}_*              logs/STAGE_5_SEARCH.DONE (full run, all folds)
    submit   python src/stage5_submit.py      -> submissions/sub_v1_{primary,conservative,cliff_safe}.json (+ --check),
                submissions/SHA256SUMS.txt, diagnostics/stage5_submit_stats.json       logs/STAGE_5_SUBMIT.DONE
    report   python src/stage5_report.py      -> diagnostics/v1_full_report.md, v1_report_data.json,
                diagnostics/worst_cases_vis/                         logs/STAGE_5_REPORT.DONE + logs/STAGE_5.DONE
A sub-stage whose DONE flag exists is skipped unless --force (smoke runs never write DONE flags, so they always run;
stage5_search itself resumes its finished internal steps from cache/scratch/stage5/search_state.json).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

SUB = {"search": ("stage5_search.py", "STAGE_5_SEARCH"), "submit": ("stage5_submit.py", "STAGE_5_SUBMIT"),
       "report": ("stage5_report.py", "STAGE_5_REPORT")}


def sh(args: list):
    cmd = [sys.executable] + [str(a) for a in args]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(C.PLAN_MAIN))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", default="search,submit,report")
    ap.add_argument("--folds", default=None, help="search folds (default: all 5; smoke: 0,1)")
    ap.add_argument("--workers", type=int, default=None, help="CPU processes (default: configs stage5.workers)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    bad = [s for s in steps if s not in SUB]
    if bad:
        raise SystemExit(f"unknown steps {bad}; choose from {list(SUB)}")
    w = ["--workers", args.workers] if args.workers else []
    for s in SUB:                                       # fixed order
        if s not in steps:
            continue
        script, flag = SUB[s]
        if C.is_done(flag) and not args.force:
            print(f"[stage5_all] {s}: {C.done_flag(flag)} exists - skip (use --force)")
            continue
        extra = []
        if s == "search":
            extra = (["--folds", args.folds] if args.folds else []) + (["--force"] if args.force else [])
        sh([C.SRC / script] + w + extra)


if __name__ == "__main__":
    main()
