# -*- coding: utf-8 -*-
"""Stage 4 driver (PLAN.md 四, Stage 4): features -> cause classifier -> VLM (per fold, GPU lock per fold) -> MBR.

    python src/stage4_all.py                                  # full stage, all folds, resumable
    python src/stage4_all.py --folds 0,1 --steps vlm          # only some sub-steps / folds
    python src/stage4_all.py --steps features,clf,mbr --force # CPU parts again (VLM adapters are kept)

Sub-steps (each one is also runnable on its own, see the module docstrings):
    features  python src/stage4_features.py [--force]                                    CPU  (~1-2 min; thermal_v2
              columns read from crop_cls_probs, or recomputed (~+1 min) if stage 3 did not deliver them)
    clf       python src/stage4_clf.py [--folds ..] [--force] [--skip-ablations]        CPU  (~1 min + ~5 min of
              report-only ablation refits: no_low_res_flag / no_v2_geo / no_abs_size / no_geometry / no_v2 / no_rt_twins)
    vlm       flock /tmp/aicup_gpu.lock python src/stage4_vlm.py --folds k --steps train,infer   GPU per fold
              python src/stage4_vlm.py --steps merge                                     CPU
    mbr       python src/stage4_mbr.py --steps study,mbr                                 CPU  (~1 min)
The VLM lock is taken per fold so other GPU jobs can run between folds. Each sub-step skips work whose outputs
exist (use --force / --force-vlm to redo). logs/STAGE_4.DONE is written by stage4_mbr after a full run.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import stage4_common as S  # noqa: E402

LOCK = "/tmp/aicup_gpu.lock"


def sh(args: list, lock: bool = False):
    # AICUP_GPU_LOCK_HELD=1: a parent (e.g. `flock /tmp/aicup_gpu.lock bash src/run_v1.sh`) already holds the GPU
    # lock -> taking it again from a child would deadlock
    lock = lock and os.environ.get("AICUP_GPU_LOCK_HELD", "0") != "1"
    cmd = (["flock", LOCK] if lock else []) + [sys.executable] + [str(a) for a in args]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(C.PLAN_MAIN))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", default=None)
    ap.add_argument("--steps", default="features,clf,vlm,mbr")
    ap.add_argument("--force", action="store_true", help="redo features / clf fold models")
    ap.add_argument("--force-vlm", action="store_true", help="retrain VLM adapters and redo inference")
    args = ap.parse_args()
    folds = S.parse_folds(args.folds)
    steps = args.steps.split(",")
    src = C.SRC
    fl = ",".join(map(str, folds))
    if "features" in steps:
        sh([src / "stage4_features.py"] + (["--force"] if args.force else []))
    if "clf" in steps:
        sh([src / "stage4_clf.py", "--folds", fl] + (["--force"] if args.force else []))
    if "vlm" in steps:
        for k in folds:
            sh([src / "stage4_vlm.py", "--folds", k, "--steps", "train,infer"]
               + (["--force-train", "--force-infer"] if args.force_vlm else []), lock=True)
        sh([src / "stage4_vlm.py", "--steps", "merge"])
    if "mbr" in steps:
        sh([src / "stage4_mbr.py", "--steps", "study,mbr"])


if __name__ == "__main__":
    main()
