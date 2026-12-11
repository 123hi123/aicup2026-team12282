# -*- coding: utf-8 -*-
"""Stage 0 driver: runs every Stage-0 sub-step in dependency order and writes logs/STAGE_0.DONE.

    python src/stage0_all.py                 # full run (resumable: finished sub-steps are skipped)
    python src/stage0_all.py --finalize-only # only aggregate existing outputs into logs/STAGE_0.DONE
    python src/stage0_all.py --force         # recompute everything

Order: gpu_monitor start -> hw probe [GPU] -> reason bank [GPU] -> official baseline usage A + train detection
[GPU] -> train conversion + audit [CPU].  GPU sub-steps acquire /tmp/aicup_gpu.lock themselves (via flock(1)),
so do NOT wrap this driver in flock (that would deadlock); if an outer process already holds the lock, export
AICUP_GPU_LOCK_HELD=1 and the driver will run the GPU steps directly.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import common

GPU_LOCK = "/tmp/aicup_gpu.lock"
SRC = common.SRC


def run(args: list, gpu: bool):
    cmd = [sys.executable] + [str(a) for a in args]
    if gpu and os.environ.get("AICUP_GPU_LOCK_HELD") != "1":
        cmd = ["flock", GPU_LOCK] + cmd
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(common.PLAN_MAIN), check=True)


def finalize() -> dict:
    need = {"hw": common.LOGS / "hw_env.json",
            "usage_a": common.DIAG / "official_baseline_usageA.json",
            "audit": common.DIAG / "official_baseline_train_audit.json",
            "bank": common.CACHE / "sentence_bank.json",
            "bank_report": common.DIAG / "bertbank_report.json"}
    missing = [k for k, p in need.items() if not p.exists()]
    if missing:
        raise SystemExit(f"cannot finalize STAGE_0, missing outputs: {missing}")
    hw = common.read_json(need["hw"])["summary"]
    ua = common.read_json(need["usage_a"])
    au = common.read_json(need["audit"])
    bank = common.read_json(need["bank"])
    rep = common.read_json(need["bank_report"])
    g = rep["sanity"]["S"]["global_constant_strategies"]
    fp = au["anomaly_pred_analysis"]["G05_G12"]
    timing = []
    if (common.LOGS / "timing.jsonl").exists():
        for ln in (common.LOGS / "timing.jsonl").read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if r.get("name", "").startswith(("stage0", "stage0_")):
                timing.append(r)
    info = {
        "hw": {k: hw.get(k) for k in ("gpu", "vram_gb", "driver", "cuda_runtime", "torch", "bf16",
                                       "power_limit_w", "batch_profile", "data_ok")},
        "official_baseline_usage_a": {"submission": ua["submission"], "sha256": ua["sha256"],
                                      "sha256_matches_official": ua["sha256_matches_official"],
                                      "check_passed": ua["make_submission_check"]["passed"],
                                      "n_objects": ua["n_objects"]},
        "train_audit_in_sample": {
            "F1_TIoU": au["overall"]["F1_TIoU"],
            "F1_c": {c: d["F1_c"] for c, d in au["overall"]["per_class"].items()},
            "F1_c_by_modality": {m: {c: d["F1_c"] for c, d in v["per_class"].items() if d["n_gt"] or d["n_pred"]}
                                 for m, v in au["by_modality"].items()},
            "worst_groups": au["worst_groups_by_F1_TIoU"][:4],
            "G05_G12_anomaly_preds": fp["n_anomaly_preds"], "G05_G12_false_positives": fp["n_false_positive"],
            "anomaly_recall_iou50": {k: v["recall_iou50"] for k, v in au["anomaly_matching"].items()
                                     if k.startswith(("class:", "cause:"))},
        },
        "reason_bank": {"k": bank["k"],
                        "clusters": {c: [d["n_sentences"], d["n_instances"]] for c, d in bank["clusters"].items()},
                        "n_candidates": bank["n_candidates"], "n_hedges_kept": bank["n_hedges_kept"],
                        "F1_TEXT_uniform_mbr": round(g["uniform_probs_mbr[all]"]["F1_TEXT"], 4),
                        "F1_TEXT_best_constant": round(g["best_harmonic_constant[all]"]["F1_TEXT"], 4)},
        "stage0_compute_sec": round(sum(r.get("sec", 0) for r in timing), 1),
    }
    common.mark_done("STAGE_0", info)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--finalize-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-monitor", action="store_true", help="do not start src/gpu_monitor.sh")
    ap.add_argument("--workers", type=int, default=min(20, max(1, (os.cpu_count() or 4) - 2)))
    args = ap.parse_args()
    f = ["--force"] if args.force else []
    if not args.finalize_only:
        if not args.no_monitor:
            subprocess.run(["bash", str(SRC / "gpu_monitor.sh"), "start", "30"], check=False)
        run([SRC / "stage0_hw_probe.py", *f], gpu=True)
        run([SRC / "stage0_bertbank.py", *f], gpu=True)
        run([SRC / "stage0_official_baseline.py", "--steps", "usage_a,train_detect", *f], gpu=True)
        run([SRC / "stage0_official_baseline.py", "--steps", "train_dets,audit", "--workers", args.workers, *f],
            gpu=False)
    info = finalize()
    print(json.dumps(info, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
