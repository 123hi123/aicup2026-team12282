# -*- coding: utf-8 -*-
"""Stage 0: anchor plan_v1 on the official baseline.

Steps (comma list via --steps, default all, each resumable; --force recomputes):
  usage_a       official pipeline "用法 A" (shipped PRB detector + shipped Qwen reason model, no training) on test:
                pipeline.py ir-norm detect dets sft-data eval submit --reason-model weights/qwen_reason
                -> submissions/sub_v0_official_baseline.json (+ make_submission --check, sha256 vs official)
                -> diagnostics/official_baseline_usageA.json
  train_detect  the same PRB detector / imgsz 1280 / conf 0.05 / iou 0.45 as the pipeline's detect step, over all
                1,046 train EO and IR images -> cache/official_baseline_work/detect_train/train_{EO,IR}/labels
  train_dets    the baseline's own reason/yolo2dets.py conversion (default per-class conf 0.25, modality filtering,
                anomaly-replaces-panel), run with --test-root pointing at train; keys remapped to train/...
                -> cache/official_baseline_work/train_preds.json (+ _norules, _raw005 variants)
  audit         fastscore per-image stats -> per group / modality / class, anomaly matching per hidden cause,
                anomaly false positives (G05-G12, normal panels, cross-modal), confidence sweeps, worst images
                -> diagnostics/official_baseline_train_audit.json

GPU steps are usage_a and train_detect; wrap them in the shared lock, e.g.
  flock /tmp/aicup_gpu.lock python src/stage0_official_baseline.py --steps usage_a,train_detect
  python src/stage0_official_baseline.py --steps train_dets,audit --workers 20
The detector was trained on train, so the audit is in-sample (optimistic).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

import common
import fastscore

BW = common.CACHE / "official_baseline_work"            # the pipeline's --work directory
PRB = common.BASELINE / "prb"
DET_WEIGHTS = PRB / "runs" / "train" / "pv" / "weights" / "best.pt"
DET_IMG, DET_CONF, DET_IOU = 1280, 0.05, 0.45            # identical to pipeline.py's detect step
DEFAULT_CONF = "solar_panel=0.25,hotspot=0.25,crack=0.25"   # pipeline.py DEFAULT_CONF
OFFICIAL_SHA256 = "7a45f309436cfbe2e3b53760ad799d85a866217afd14efe3809a6f664ab5096e"
SUB_OUT = common.SUBS / "sub_v0_official_baseline.json"
USAGE_A_JSON = common.DIAG / "official_baseline_usageA.json"
AUDIT_JSON = common.DIAG / "official_baseline_train_audit.json"
DET_TRAIN = BW / "detect_train"
DET_TRAIN_MANIFEST = DET_TRAIN / "_detect_train.json"
TRAIN_PREDS = BW / "train_preds.json"                   # baseline output (rules applied) keyed train/...
TRAIN_PREDS_NORULES = BW / "train_preds_norules.json"   # conf 0.25, no modality filter / panel removal
TRAIN_PREDS_RAW = BW / "train_preds_raw005.json"        # conf >= 0.05, no rules (for threshold sweeps)
ALLOWED = {"EO": {"solar_panel", "crack"}, "IR": {"solar_panel", "hotspot"}}   # yolo2dets.ALLOWED
NORMAL_GROUPS = tuple(f"G{i:02d}" for i in range(5, 13))
STEPS = ("usage_a", "train_detect", "train_dets", "audit")


# ----------------------------------------------------------------------------- helpers
def child_env() -> dict:
    # UTF-8 like pipeline.run(); no .pyc files written into the read-only shared_data tree
    return dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")


def run(cmd, cwd, log_path) -> str:
    """Run a command, stream its output to stdout and to log_path, raise on failure; returns the output."""
    cmd = [str(c) for c in cmd]
    print("$ " + " ".join(cmd), flush=True)
    lines = []
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n### {time.strftime('%Y-%m-%d %H:%M:%S')} cwd={cwd}\n$ {' '.join(cmd)}\n")
        p = subprocess.Popen(cmd, cwd=str(cwd), env=child_env(), stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            sys.stdout.write(line)
            log.write(line)
            lines.append(line)
        rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"command failed (rc={rc}): {' '.join(cmd)}  (see {log_path})")
    return "".join(lines)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_color_bgr(im) -> bool:
    """tools/ir_gray.py is_color(): mean over pixels of (max - min over channels) > 2."""
    px = im.astype(np.int16)
    return float((px.max(2) - px.min(2)).mean()) > 2.0


def ensure_eval_kit_links():
    """The baseline README expects data/{make_submission.py,test_images.csv,sample_submission.json}."""
    d = common.BASELINE / "data"
    for name in ("make_submission.py", "test_images.csv", "sample_submission.json"):
        dst, src = d / name, common.EVAL_KIT / name
        if src.exists() and not dst.exists():
            try:
                dst.symlink_to(src)
            except OSError as e:
                print(f"note: could not link {dst}: {e}")


def load_dets_as_preds(path, split="train") -> dict:
    """yolo2dets output {test/MOD/image/x.jpg: {width,height,objects}} -> {split/MOD/image/x.jpg: [objs]}."""
    d = common.read_json(path)
    out = {}
    for k, v in d.items():
        _, mod, _, fn = k.split("/")
        out[f"{split}/{mod}/image/{fn}"] = [{"label": o["label"], "points": o["points"], "conf": o.get("conf", 1.0)}
                                            for o in v["objects"]]
    return out


def aabb(points):
    p = np.asarray(points, dtype=np.float64)
    return float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())


def aabb_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def apply_baseline_rules(objs, mod, conf: dict):
    """Re-implementation of yolo2dets (per-class conf filter + postprocess) on already-converted boxes;
    used only for threshold sweeps and verified against the real yolo2dets output."""
    objs = [o for o in objs if o["conf"] >= conf.get(o["label"], 0.25) and o["label"] in ALLOWED[mod]]
    anom = [aabb(o["points"]) for o in objs if o["label"] in fastscore.ANOMALY]
    return [o for o in objs if not (o["label"] == "solar_panel" and any(aabb_iou(aabb(o["points"]), a) >= 0.5
                                                                         for a in anom))]


def r4(x):
    return round(float(x), 4)


def compact(agg: dict) -> dict:
    return {"F1_TIoU": r4(agg["F1_TIoU"]), "classes_used": agg["classes_used"],
            "per_class": {c: {k: (r4(v) if isinstance(v, float) else v) for k, v in d.items()}
                          for c, d in agg["per_class"].items()}}


# ----------------------------------------------------------------------------- step: usage A
def step_usage_a(force: bool):
    ensure_eval_kit_links()
    log = common.LOGS / "stage0_official_baseline_usageA.log"
    sub_work = BW / "submission.json"
    t0 = time.time()
    if force or not sub_work.exists() or not SUB_OUT.exists():
        BW.mkdir(parents=True, exist_ok=True)
        with common.timed("stage0_baseline.usage_a"):
            out = run([sys.executable, common.BASELINE / "pipeline.py", "ir-norm", "detect", "dets", "sft-data",
                       "eval", "submit", "--reason-model", "weights/qwen_reason",
                       "--train-root", common.DATA / "train", "--test-root", common.DATA / "test",
                       "--work", BW], cwd=common.BASELINE, log_path=log)
        shutil.copyfile(sub_work, SUB_OUT)
        common.write_json(BW / "_usageA_stdout_tail.json", {"tail": out.splitlines()[-400:],
                                                            "sec": round(time.time() - t0, 1)})
    else:
        print(f"usage A outputs exist ({SUB_OUT}) - re-checking only")
    tail = common.read_json(BW / "_usageA_stdout_tail.json") if (BW / "_usageA_stdout_tail.json").exists() else {}

    # official format check
    chk = subprocess.run([sys.executable, str(common.EVAL_KIT / "make_submission.py"), "--check", str(SUB_OUT)],
                         cwd=str(common.EVAL_KIT), env=child_env(), capture_output=True, text=True,
                         encoding="utf-8", errors="replace")
    digest = sha256(SUB_OUT)
    sub = common.read_json(SUB_OUT)
    counts = collections.defaultdict(collections.Counter)
    reasons = collections.defaultdict(collections.Counter)
    for k, objs in sub.items():
        mod = k.split("/")[1]
        for o in objs:
            counts[mod][o["label"]] += 1
            if o["label"] in fastscore.ANOMALY:
                reasons[o["label"]][(o.get("reason") or "").strip()] += 1
    cause_mix = {}
    try:
        import reasonbank as rb
        for lab, cnt in reasons.items():
            mix = collections.Counter()
            for r, n in cnt.items():
                mix[rb.cause_of_reason(r, label=lab)] += n
            cause_mix[lab] = dict(mix.most_common())
    except FileNotFoundError:
        cause_mix = {"note": "reason bank not built yet - rerun usage_a after stage0_bertbank for the cause mix"}
    log_lines = tail.get("tail", [])
    eval_block, grab = [], False
    for ln in log_lines:
        if ln.startswith("=" * 20) and " eval " in ln:
            grab = True
            continue
        if ln.startswith("=" * 20) and grab:
            break
        if grab and ln.strip() and not ln.startswith("$"):
            eval_block.append(ln.rstrip())
    res = {
        "submission": str(SUB_OUT), "sha256": digest, "official_sha256": OFFICIAL_SHA256,
        "sha256_matches_official": digest == OFFICIAL_SHA256,
        "sha_note": "official hash was produced on Windows 11 / RTX 5060 Ti / pinned requirements; a different GPU, "
                    "driver or package versions (numpy/pandas/Pillow) can change a few boxes or reasons",
        "make_submission_check": {"returncode": chk.returncode, "passed": chk.returncode == 0,
                                  "output_tail": (chk.stdout + chk.stderr).splitlines()[-25:]},
        "n_images": len(sub), "n_objects": int(sum(len(v) for v in sub.values())),
        "counts_by_modality": {m: dict(c) for m, c in counts.items()},
        "n_distinct_reasons": {lab: len(c) for lab, c in reasons.items()},
        "top_reasons": {lab: [[r, n] for r, n in c.most_common(10)] for lab, c in reasons.items()},
        "predicted_cause_mix": cause_mix,
        "eval_step_output": eval_block,
        "pipeline_runtime_sec": tail.get("sec"),
        "command": "python pipeline.py ir-norm detect dets sft-data eval submit --reason-model weights/qwen_reason "
                   f"--train-root {common.DATA / 'train'} --test-root {common.DATA / 'test'} --work {BW}",
    }
    common.write_json(USAGE_A_JSON, res)
    print(f"usage A: sha256 {digest} (official match: {res['sha256_matches_official']}), "
          f"check rc={chk.returncode}, objects {res['n_objects']}")
    return res


# ----------------------------------------------------------------------------- step: train detection
def step_train_detect(force: bool):
    import cv2
    log = common.LOGS / "stage0_official_baseline_train_detect.log"
    want = {"det_weights": str(DET_WEIGHTS), "det_img": DET_IMG, "conf_thres": DET_CONF, "iou_thres": DET_IOU,
            "train_root": str(common.DATA / "train")}
    if DET_TRAIN_MANIFEST.exists() and not force:
        have = common.read_json(DET_TRAIN_MANIFEST)
        if all(have.get(k) == v for k, v in want.items()):
            print(f"train detections exist ({DET_TRAIN_MANIFEST}) - skip")
            return have
    shutil.rmtree(DET_TRAIN, ignore_errors=True)     # detect.py appends to txt files -> must start clean
    DET_TRAIN.mkdir(parents=True, exist_ok=True)
    # IR source exactly as pipeline.ir_source(): gray images are used as-is, pseudo-colour ones via ir_gray.py
    ir_src = common.DATA / "train" / "IR" / "image"
    n_color = sum(is_color_bgr(cv2.imread(str(p))) for p in sorted(ir_src.glob("*.jpg")))
    if n_color:
        gray_dir = BW / "train_IR_gray"
        shutil.rmtree(gray_dir, ignore_errors=True)
        run([sys.executable, common.BASELINE / "tools" / "ir_gray.py", "--images", ir_src, "--out", gray_dir],
            cwd=common.BASELINE, log_path=log)
        ir_src = gray_dir
    srcs = {"EO": common.DATA / "train" / "EO" / "image", "IR": ir_src}
    n_boxes = {}
    t0 = time.time()
    for mod in common.MODS:
        with common.timed(f"stage0_baseline.train_detect.{mod}"):
            run([sys.executable, "detect.py", "--weights", DET_WEIGHTS, "--source", srcs[mod],
                 "--img-size", DET_IMG, "--conf-thres", DET_CONF, "--iou-thres", DET_IOU, "--save-txt",
                 "--save-conf", "--nosave", "--no-trace", "--device", "0", "--project", DET_TRAIN,
                 "--name", f"train_{mod}", "--exist-ok"], cwd=PRB, log_path=log)
        ld = DET_TRAIN / f"train_{mod}" / "labels"
        n_boxes[mod] = sum(sum(1 for ln in open(f, encoding="utf-8") if ln.strip()) for f in ld.glob("*.txt"))
    man = {**want, "n_train_ir_pseudocolour": int(n_color), "ir_source": str(ir_src),
           "n_boxes_conf005": n_boxes, "sec": round(time.time() - t0, 1)}
    common.write_json(DET_TRAIN_MANIFEST, man)
    return man


# ----------------------------------------------------------------------------- step: conversion
def step_train_dets(force: bool):
    if not DET_TRAIN_MANIFEST.exists():
        raise SystemExit("run --steps train_detect first")
    log = common.LOGS / "stage0_official_baseline_train_dets.log"
    variants = [(TRAIN_PREDS, DEFAULT_CONF, False), (TRAIN_PREDS_NORULES, DEFAULT_CONF, True),
                (TRAIN_PREDS_RAW, "solar_panel=0.05,hotspot=0.05,crack=0.05", True)]
    for out, conf, norules in variants:
        if out.exists() and not force:
            print(f"{out.name} exists - skip")
            continue
        tmp = BW / ("_yolo2dets_" + out.name)
        cmd = [sys.executable, common.BASELINE / "reason" / "yolo2dets.py", "--test-root", common.DATA / "train",
               "--eo-labels", DET_TRAIN / "train_EO" / "labels", "--ir-labels", DET_TRAIN / "train_IR" / "labels",
               "--prb-dir", PRB, "--weights", DET_WEIGHTS, "--conf", conf, "--out", tmp]
        with common.timed(f"stage0_baseline.yolo2dets.{out.stem}"):
            run(cmd + (["--no-rules"] if norules else []), cwd=common.BASELINE, log_path=log)
        preds = load_dets_as_preds(tmp)
        missing = set(common.load_gt()) - set(preds)
        if missing:
            raise RuntimeError(f"{len(missing)} train keys missing from {tmp}")
        common.write_json(out, preds)
        tmp.unlink()
    return {p.name: p.exists() for p, _, _ in variants}


# ----------------------------------------------------------------------------- step: audit
def _anomaly_pred_analysis(preds, gt, keys, grp):
    """Classify every predicted anomaly box: matched-class IoU>=0.5 / partial / on a normal GT panel / other."""
    rows = []
    for k in keys:
        _, mod, stem = common.parse_key(k)
        gobjs = gt.get(k, [])
        for o in preds.get(k, []):
            if o["label"] not in fastscore.ANOMALY:
                continue
            same = [g for g in gobjs if g["label"] == o["label"]]
            pan = [g for g in gobjs if g["label"] == "solar_panel"]
            iou_same = max((common.poly_iou(o["points"], g["points"]) for g in same), default=0.0)
            iou_pan = max((common.poly_iou(o["points"], g["points"]) for g in pan), default=0.0)
            other_anom = [g for g in gobjs if g["label"] in fastscore.ANOMALY and g["label"] != o["label"]]
            iou_other = max((common.poly_iou(o["points"], g["points"]) for g in other_anom), default=0.0)
            if iou_same >= 0.5:
                kind = "match_iou>=0.5"
            elif iou_same > 0:
                kind = "partial_same_class"
            elif iou_pan >= 0.5:
                kind = "fp_on_normal_panel"
            elif iou_other >= 0.5:
                kind = "fp_wrong_anomaly_class"
            elif iou_pan > 0:
                kind = "fp_partial_panel"
            else:
                kind = "fp_background"
            rows.append({"key": k, "mod": mod, "group": grp[stem], "label": o["label"], "conf": o.get("conf", 1.0),
                         "kind": kind, "iou_same": iou_same, "iou_panel": iou_pan})
    return rows


def _summ_rows(rows, by):
    out = collections.defaultdict(collections.Counter)
    for r in rows:
        out[by(r)][f"{r['label']}:{r['kind']}"] += 1
        out[by(r)][f"{r['label']}:total"] += 1
    return {k: dict(sorted(v.items())) for k, v in sorted(out.items())}


def _class_only(d, cls):
    return {k: [o for o in v if o["label"] == cls] for k, v in d.items()}


def step_audit(workers: int, force: bool):
    if AUDIT_JSON.exists() and not force:
        print(f"{AUDIT_JSON} exists - skip (use --force)")
        return common.read_json(AUDIT_JSON)
    t0 = time.time()
    gt = common.load_gt()
    grp = common.groups()
    keys = sorted(gt)
    preds = common.read_json(TRAIN_PREDS)
    norules = common.read_json(TRAIN_PREDS_NORULES)
    raw = common.read_json(TRAIN_PREDS_RAW)
    stem_of = {k: common.parse_key(k)[2] for k in keys}
    mod_of = {k: common.parse_key(k)[1] for k in keys}
    groups_sorted = sorted(set(grp.values()))

    with common.timed("stage0_baseline.audit.fastscore"):
        stats = fastscore.all_image_stats(preds, gt, keys, workers=workers)

    overall = fastscore.aggregate(stats, keys)
    by_mod = {m: compact(fastscore.aggregate(stats, [k for k in keys if mod_of[k] == m])) for m in common.MODS}
    by_group = {}
    for g in groups_sorted:
        gk = [k for k in keys if grp[stem_of[k]] == g]
        by_group[g] = {"n_images_pairs": len(gk) // 2, "all": compact(fastscore.aggregate(stats, gk)),
                       **{m: compact(fastscore.aggregate(stats, [k for k in gk if mod_of[k] == m]))
                          for m in common.MODS}}
    worst_groups = sorted(groups_sorted, key=lambda g: by_group[g]["all"]["F1_TIoU"])

    # -------- anomaly matching (text-relevant: same class, IoU>=0.5, one-to-one) + per hidden cause
    try:
        import reasonbank as rb
        gtc = rb.gt_with_causes(gt)
        have_bank = True
    except FileNotFoundError:
        gtc, have_bank = gt, False
    match = collections.defaultdict(lambda: [0, 0])          # (cls|cause|group) -> [matched, total]
    for k in keys:
        grows = gtc[k]
        if not any(o["label"] in fastscore.ANOMALY for o in grows):
            continue
        matched = {gi for gi, _, _ in fastscore.match_anomalies(preds.get(k, []), grows)}
        for gi, o in enumerate(grows):
            if o["label"] not in fastscore.ANOMALY:
                continue
            for tag in (f"class:{o['label']}", f"group:{grp[stem_of[k]]}:{o['label']}",
                        f"cause:{o.get('cause')}" if have_bank else None):
                if tag:
                    match[tag][0] += gi in matched
                    match[tag][1] += 1
    anomaly_matching = {t: {"matched": m, "total": n, "recall_iou50": r4(m / n) if n else None}
                        for t, (m, n) in sorted(match.items())}

    # -------- anomaly prediction analysis (FP taxonomy)
    with common.timed("stage0_baseline.audit.anomaly_fp"):
        arows = _anomaly_pred_analysis(preds, gt, keys, grp)
    normal_rows = [r for r in arows if r["group"] in NORMAL_GROUPS]
    fp_kinds = {"fp_on_normal_panel", "fp_partial_panel", "fp_background", "fp_wrong_anomaly_class"}
    top_fp_imgs = collections.Counter(r["key"] for r in arows if r["kind"] in fp_kinds)
    g07_crack_gt = sum(1 for k in keys if grp[stem_of[k]] == "G07" for o in gt[k] if o["label"] == "crack")
    anomaly_fp = {
        "by_group": _summ_rows(arows, lambda r: r["group"]),
        "by_modality": _summ_rows(arows, lambda r: r["mod"]),
        "G05_G12": {
            "n_anomaly_preds": len(normal_rows),
            "n_false_positive": sum(r["kind"] in fp_kinds or r["kind"] == "partial_same_class" for r in normal_rows),
            "by_group": _summ_rows(normal_rows, lambda r: r["group"]),
            "note": f"G05-G12 contain no hotspot GT; G07 contains {g07_crack_gt} crack GT (external impact), so "
                    "only its unmatched crack boxes are false positives",
        },
        "top_fp_images": [{"key": k, "group": grp[stem_of[k]], "n_fp": n} for k, n in top_fp_imgs.most_common(25)],
    }

    # -------- cross-modal predictions before modality filtering (yolo2dets --no-rules)
    cross = {}
    for name, d, thr in (("conf>=0.25", norules, 0.25), ("conf>=0.05", raw, 0.05)):
        c = collections.defaultdict(collections.Counter)
        for k in keys:
            for o in d.get(k, []):
                if o.get("conf", 1) < thr:
                    continue
                if (mod_of[k] == "EO" and o["label"] == "hotspot") or (mod_of[k] == "IR" and o["label"] == "crack"):
                    c[grp[stem_of[k]]][f"{o['label']}_on_{mod_of[k]}"] += 1
        cross[name] = {"total": dict(sum((cc for cc in c.values()), collections.Counter())),
                       "by_group": {g: dict(v) for g, v in sorted(c.items())}}

    # -------- re-implementation check of yolo2dets rules (needed for the sweeps below)
    conf0 = {"solar_panel": 0.25, "hotspot": 0.25, "crack": 0.25}
    re_pred = {k: apply_baseline_rules(raw.get(k, []), mod_of[k], conf0) for k in keys}
    mism = sum(1 for k in keys if sorted(json.dumps(o, sort_keys=True) for o in re_pred[k]) !=
               sorted(json.dumps(o, sort_keys=True) for o in preds.get(k, [])))

    # -------- confidence sweeps
    sweeps = {}
    with common.timed("stage0_baseline.audit.sweeps"):
        for cls, mod in (("crack", "EO"), ("hotspot", "IR")):
            mk = [k for k in keys if mod_of[k] == mod]
            g_cls = _class_only({k: gt[k] for k in mk}, cls)
            pts = []
            for t in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7):
                p_cls = {k: [o for o in raw.get(k, []) if o["label"] == cls and o["conf"] >= t] for k in mk}
                agg = fastscore.aggregate(fastscore.all_image_stats(p_cls, g_cls, mk, workers=0), mk)["per_class"][cls]
                nm = sum(len(fastscore.match_anomalies(p_cls[k], g_cls[k])) for k in mk if g_cls[k])
                pts.append({"conf": t, "F1": r4(agg["F1_c"]), "R": r4(agg["R_c"]), "P": r4(agg["P_c"]),
                            "n_pred": agg["n_pred"], "n_matched_iou50": nm, "n_gt": agg["n_gt"]})
            sweeps[cls] = pts
        pts = []
        g_pan = _class_only(gt, "solar_panel")
        for t in (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6):
            conf_t = dict(conf0, solar_panel=t)
            p_pan = {k: [o for o in apply_baseline_rules(raw.get(k, []), mod_of[k], conf_t)
                         if o["label"] == "solar_panel"] for k in keys}
            st = fastscore.all_image_stats(p_pan, g_pan, keys, workers=workers)
            row = {"conf": t}
            for name, kk in (("all", keys), ("EO", [k for k in keys if mod_of[k] == "EO"]),
                             ("IR", [k for k in keys if mod_of[k] == "IR"])):
                a = fastscore.aggregate(st, kk)["per_class"]["solar_panel"]
                row[name] = {"F1": r4(a["F1_c"]), "R": r4(a["R_c"]), "P": r4(a["P_c"]), "n_pred": a["n_pred"]}
            pts.append(row)
        sweeps["solar_panel"] = pts

    # -------- worst images (mean per-image class F1 over classes present in GT or prediction)
    per_img = []
    for k in keys:
        f1s, info = [], {}
        for c in fastscore.CLASSES:
            sr, ng, ss, npd = stats[k][c]
            if ng == 0 and npd == 0:
                continue
            R = sr / ng if ng else 0.0
            P = ss / npd if npd else 0.0
            F = 2 * R * P / (R + P) if R + P > 0 else 0.0
            f1s.append(F)
            info[c] = {"n_gt": ng, "n_pred": npd, "F1": r4(F)}
        per_img.append({"key": k, "group": grp[stem_of[k]], "mean_F1": r4(np.mean(f1s)) if f1s else 1.0, **info})
    per_img.sort(key=lambda d: d["mean_F1"])

    res = {
        "note": "IN-SAMPLE / OPTIMISTIC: the official PRB detector was trained on these train images "
                "(random 90/10 split, not group-aware), so these numbers upper-bound its generalisation.",
        "setup": {"detector": str(DET_WEIGHTS), "img_size": DET_IMG, "detect_conf": DET_CONF, "detect_iou": DET_IOU,
                  "yolo2dets_conf": DEFAULT_CONF, "rules": "modality filter + anomaly box removes overlapping panel",
                  "scorer": "plan_v1/src/fastscore.py (official metric)", "n_images": len(keys)},
        "overall": compact(overall),
        "by_modality": by_mod,
        "by_group": by_group,
        "worst_groups_by_F1_TIoU": [{"group": g, "F1_TIoU": by_group[g]["all"]["F1_TIoU"]} for g in worst_groups],
        "anomaly_matching": anomaly_matching,
        "anomaly_pred_analysis": anomaly_fp,
        "cross_modal_before_filtering": cross,
        "rules_reimplementation_mismatched_images": mism,
        "conf_sweeps": sweeps,
        "worst_images": per_img[:40],
        "runtime_sec": round(time.time() - t0, 1),
    }
    common.write_json(AUDIT_JSON, res)
    print(f"audit: F1_TIoU {overall['F1_TIoU']:.4f}  "
          + "  ".join(f"{c} {overall['per_class'][c]['F1_c']:.4f}" for c in fastscore.CLASSES)
          + f"  ({res['runtime_sec']} s)")
    return res


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", default=",".join(STEPS), help=f"comma list of {STEPS}")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=min(20, max(1, (os.cpu_count() or 4) - 2)))
    args = ap.parse_args()
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    bad = [s for s in steps if s not in STEPS]
    if bad:
        raise SystemExit(f"unknown steps {bad}; choose from {STEPS}")
    BW.mkdir(parents=True, exist_ok=True)
    summary = {}
    if "usage_a" in steps:
        r = step_usage_a(args.force)
        summary["usage_a"] = {"sha256_matches_official": r["sha256_matches_official"], "sha256": r["sha256"],
                              "check_passed": r["make_submission_check"]["passed"], "n_objects": r["n_objects"]}
    if "train_detect" in steps:
        summary["train_detect"] = step_train_detect(args.force)
    if "train_dets" in steps:
        summary["train_dets"] = step_train_dets(args.force)
    if "audit" in steps:
        r = step_audit(args.workers, args.force)
        summary["audit"] = {"F1_TIoU": r["overall"]["F1_TIoU"],
                            "F1_c": {c: r["overall"]["per_class"][c]["F1_c"] for c in fastscore.CLASSES}}
    if all(s in steps for s in STEPS) or (SUB_OUT.exists() and AUDIT_JSON.exists() and USAGE_A_JSON.exists()):
        ua, au = common.read_json(USAGE_A_JSON), common.read_json(AUDIT_JSON)
        common.mark_done("STAGE_0_BASELINE", {
            "usage_a_sha256_match": ua["sha256_matches_official"], "usage_a_check_passed":
                ua["make_submission_check"]["passed"], "train_audit_F1_TIoU": au["overall"]["F1_TIoU"]})
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=common._json_default))


if __name__ == "__main__":
    main()
