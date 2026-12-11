# -*- coding: utf-8 -*-
"""Stage 2b (PLAN.md strategy 2): train + infer the high-resolution EO/IR localisers (YOLO11x-seg / YOLO11x-obb, 5 folds).

    python src/stage2_detect.py --mod EO --arch seg --folds 0,1,2,3,4 --steps data,train,infer_oof,infer_test
    python src/stage2_detect.py --mod EO,IR --arch seg,obb --folds 0 --steps train          # sub-steps are resumable
    python src/stage2_detect.py --mod EO --arch seg --folds 0 --steps train --stop-after 1  # timing probe (real
        schedule; NOTE --epochs N changes the schedule: warmup = min(3, N-1) epochs -> N=1 trains without warmup
        and diverged with the auto AdamW at 1536 px, so never use --epochs for probes)

Steps per (mod, arch, fold), executed in this order:
  data        stage2_data.build_dataset (CPU; extras shared by seg/obb of the same mod/fold)
  train       Ultralytics training with cfg stage2.models.{mod}_{arch} budgets (imgsz, batch, epochs, workers,
              close_mosaic[, cache]) and the augmentation policy below.  Resumes from the run dir's last.pt if a
              previous run was interrupted.  The weights used for OOF / test inference are copied to
              checkpoints/det_{mod}_{arch}/fold{k}/best.pt (SCHEMAS.md file name = "the selected checkpoint") +
              results.csv + args.yaml, run-dir weights deleted.  Selection (stage2.ckpt_select, default 'last'): the
              FINAL epoch of the fixed schedule, so the fold-val images whose OOF predictions are produced by this
              checkpoint never took part in model selection (Ultralytics' best.pt is chosen by fitness on exactly
              those images; with ~70-90 anomalies per fold that picks val noise and biases the OOF anomaly scores
              that Stage 5 tunes its thresholds on).  'best' restores the Ultralytics best-fitness checkpoint.
              train_info.json / the DONE flag carry results.csv's best- AND last-epoch val metrics (optimism check).
              Flag logs/STAGE_2_{MOD}_{arch}_f{k}.DONE (json: metrics, sec/epoch, peak VRAM, selected checkpoint).
  infer_oof   fold model on its fold-val images        -> oof/parts/det_raw_polys/{MOD}_{arch}_f{k}.parquet
  infer_test  fold model on all test images (696)     -> test_preds/parts/det_raw_polys/{MOD}_{arch}_f{k}.parquet
              after every part the merged oof/det_raw_polys.parquet / test_preds/det_raw_polys.parquet is rebuilt
              from all parts present (file-locked, atomic) -> partial progress is always usable, re-runs idempotent.
              Flags logs/STAGE_2_{MOD}_{arch}_f{k}_{oof,test}.DONE.

Training augmentation (stage2.train_aug overrides, per-model stage2.models.X.overrides passed verbatim to Ultralytics):
  fliplr .5, flipud .5, mosaic 1.0, scale .3, translate .1, degrees/shear/perspective 0, mixup/cutmix/copy_paste 0,
  bgr 0, hsv_h 0 always; EO hsv_s .3 hsv_v .3; IR hsv_s 0 hsv_v 0 (IR channels are thermal semantics). max_det 500,
  AMP on, validation every epoch, seed = cfg seed + fold, deterministic=False (speed), cache 'ram' for IR (CPU-bound).

Inference: input = stage-1 normalised image (EO cache/eo_glare_norm, IR cache/ir_thermal_norm; test IR pseudo-colour
already inverted by stage 1), TTA none + hflip (cfg stage2.tta_hflip; predictions mapped back x -> W - x),
conf >= stage2.conf_raw, NMS IoU stage2.nms_iou, max_det, FP16.  NMS is run MULTI-LABEL (stage2.multi_label, default
true): an anchor emits every class whose score >= conf_raw, so a module scored panel .6 / crack .3 yields both rows
(single-label NMS would hide the anomaly score; Ultralytics' own validator also uses multi-label).
  seg: retina (original-resolution) box-local masks -> largest external contour (pixel-centre coords, +0.5) ->
       common.quad_from_points -> +0.5 px outward offset (pixel-edge correction: a contour through pixel centres
       under-covers the mask by half a pixel per side, costly on 11 px tiles) = `poly`; contour simplified to <= 32
       points = `raw_poly`.  Masks too small for a contour fall back to the box.
  obb: 4 corners -> order_quad, raw_poly null.
Output columns exactly per SCHEMAS.md: key, split, mod, stem, fold, arch, tta, label, conf, poly, raw_poly.

Config keys (configs/v1.yaml `stage2`, * = not in v1.yaml, defaults in brackets): conf_raw [0.01], nms_iou [0.6],
max_det [500], tta_hflip [true], models.{eo,ir}_{seg,obb}.{weights,imgsz,batch,epochs,workers,close_mosaic,cache*,
overrides*}, multi_label* [true], train_aug* [{}], infer_batch* [{EO: 8, IR: 16}], post_workers* [8],
ckpt_select* [last].
PYTORCH_CUDA_ALLOC_CONF defaults to expandable_segments:True (set before torch is imported): EO-seg reserves ~20.7 of
24 GB and Ultralytics only recovers from a CUDA OOM in the first epoch of a run.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import stage2_data as D  # noqa: E402

STAGE = "STAGE_2"
ARCHS = ("seg", "obb")
STEPS = ("data", "train", "infer_oof", "infer_test")
RAW_COLS = ["key", "split", "mod", "stem", "fold", "arch", "tta", "label", "conf", "poly", "raw_poly"]
MAX_RAW_PTS = 32


# ============================================================================ config
def s2() -> dict:
    c = dict(C.cfg().get("stage2", {}) or {})
    for k, v in {"conf_raw": 0.01, "nms_iou": 0.6, "max_det": 500, "tta_hflip": True, "multi_label": True,
                 "train_aug": {}, "infer_batch": {"EO": 8, "IR": 16}, "post_workers": 8,
                 "ckpt_select": "last"}.items():
        c.setdefault(k, v)
    return c


def model_cfg(mod: str, arch: str) -> dict:
    m = dict((s2().get("models", {}) or {}).get(f"{mod.lower()}_{arch}", {}) or {})
    m.setdefault("weights", f"yolo11x-{arch}.pt")
    m.setdefault("imgsz", 1536 if mod == "EO" else 1024)
    m.setdefault("batch", 2 if (mod == "EO" and arch == "seg") else 4)
    m.setdefault("epochs", 30)
    m.setdefault("workers", 12)
    m.setdefault("close_mosaic", 8)
    m.setdefault("cache", "ram" if mod == "IR" else False)
    m.setdefault("overrides", {})
    return m


def ttas() -> list:
    return ["none", "hflip"] if s2().get("tta_hflip", True) else ["none"]


def ckpt_dir(mod: str, arch: str, fold: int) -> Path:
    return C.CKPT / f"det_{mod.lower()}_{arch}" / f"fold{fold}"


def run_dir(mod: str, arch: str, fold: int) -> Path:
    return C.SCRATCH / "runs" / f"det_{mod.lower()}_{arch}" / f"fold{fold}"


def train_stage(mod, arch, fold) -> str:
    return f"{STAGE}_{mod}_{arch}_f{fold}"


def infer_stage(mod, arch, fold, which) -> str:
    return f"{STAGE}_{mod}_{arch}_f{fold}_{which}"


def parts_dir(which: str) -> Path:
    return (C.OOF if which == "oof" else C.TEST_PREDS) / "parts" / "det_raw_polys"


def part_path(which: str, mod: str, arch: str, fold: int) -> Path:
    return parts_dir(which) / f"{mod}_{arch}_f{fold}.parquet"


def merged_path(which: str) -> Path:
    return (C.OOF if which == "oof" else C.TEST_PREDS) / "det_raw_polys.parquet"


# ============================================================================ training
def train_args(mod: str, arch: str, fold: int, data_yaml: Path, epochs: int | None) -> dict:
    mc = model_cfg(mod, arch)
    s = s2()
    ep = int(epochs or mc["epochs"])
    a = dict(data=str(data_yaml), epochs=ep, imgsz=int(mc["imgsz"]), batch=int(mc["batch"]),
             workers=int(mc["workers"]), close_mosaic=int(mc["close_mosaic"]),
             project=str(run_dir(mod, arch, fold).parent), name=run_dir(mod, arch, fold).name, exist_ok=True,
             seed=int(C.cfg().get("seed", 2026)) + fold, deterministic=False, device=0, amp=True,
             cache=mc["cache"], max_det=int(s["max_det"]), plots=True, val=True, patience=max(ep, 100),
             verbose=True, save=True, save_period=-1,
             fliplr=0.5, flipud=0.5, mosaic=1.0, scale=0.3, translate=0.1, degrees=0.0, shear=0.0, perspective=0.0,
             mixup=0.0, cutmix=0.0, copy_paste=0.0, bgr=0.0, hsv_h=0.0,
             hsv_s=0.3 if mod == "EO" else 0.0, hsv_v=0.3 if mod == "EO" else 0.0)
    a.update(s.get("train_aug") or {})
    a.update(mc.get("overrides") or {})
    if mod == "IR":                       # never let an override colour-jitter the thermal channels
        a.update(hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, bgr=0.0)
    return a


def _read_results(csv: Path):
    import pandas as pd
    if not csv.exists():
        return None
    df = pd.read_csv(csv)
    df.columns = [c.strip() for c in df.columns]
    return df


def results_summary(csv: Path) -> dict:
    """Best / last epoch metrics from an Ultralytics results.csv (mask metrics preferred for seg)."""
    df = _read_results(csv)
    if df is None or not len(df):
        return {}
    key = next((c for c in ("metrics/mAP50-95(M)", "metrics/mAP50-95(B)") if c in df.columns), None)
    cols = [c for c in df.columns if c.startswith("metrics/")]
    ep = df[df["epoch"] <= df["epoch"].max()] if "epoch" in df.columns else df
    best = ep.loc[ep[key].idxmax()] if key else ep.iloc[-1]
    last = ep.iloc[-1]
    out = {"n_rows": int(len(df)), "select_metric": key,
           "best": {"epoch": int(best.get("epoch", -1)), **{c: round(float(best[c]), 4) for c in cols}},
           "last": {"epoch": int(last.get("epoch", -1)), **{c: round(float(last[c]), 4) for c in cols}}}
    if "time" in df.columns:
        t = df["time"].astype(float).values
        out["sec_per_epoch"] = round(float(np.median(np.diff(np.concatenate([[0.0], t])))), 1)
        out["train_sec"] = round(float(t.max()), 1)
    return out


def per_class_metrics(trainer, names) -> dict:
    """Per-class P/R/mAP of the final validation of best.pt (box, and mask for seg) from the Ultralytics trainer."""
    out = {}
    try:
        m = trainer.validator.metrics
        idx = [int(c) for c in m.ap_class_index]
        for part in ("box", "seg"):
            b = getattr(m, part, None)
            if b is None or not len(getattr(b, "all_ap", [])):
                continue
            ap50, ap = np.asarray(b.ap50), np.asarray(b.ap)
            out[part] = {names[c]: {"P": round(float(b.p[i]), 4), "R": round(float(b.r[i]), 4),
                                    "mAP50": round(float(ap50[i]), 4), "mAP50-95": round(float(ap[i]), 4)}
                         for i, c in enumerate(idx)}
    except Exception as e:                       # metrics are diagnostics only
        out["error"] = repr(e)
    return out


def _run_complete(rd: Path, epochs: int) -> bool:
    df = _read_results(rd / "results.csv")
    return df is not None and len(df) >= epochs and (rd / "weights" / "best.pt").exists()


def finalize_train(mod, arch, fold, rd: Path, info: dict):
    cd = ckpt_dir(mod, arch, fold)
    cd.mkdir(parents=True, exist_ok=True)
    sel = str(s2().get("ckpt_select", "last")).lower()
    if sel not in ("last", "best"):
        raise ValueError(f"stage2.ckpt_select must be 'last' or 'best', got {sel!r}")
    order = ("last.pt", "best.pt") if sel == "last" else ("best.pt", "last.pt")
    w = next((rd / "weights" / n for n in order if (rd / "weights" / n).exists()), None)
    if w is None:
        raise FileNotFoundError(f"no weights in {rd}")
    if w.name != f"{sel}.pt":
        print(f"[stage2_detect] WARNING: {sel}.pt missing in {rd / 'weights'} -> using {w.name}")
    shutil.copy2(w, cd / "best.pt.tmp")
    os.replace(cd / "best.pt.tmp", cd / "best.pt")
    for f in ("results.csv", "args.yaml"):
        if (rd / f).exists():
            shutil.copy2(rd / f, cd / f)
    summ = results_summary(cd / "results.csv")
    for p in (rd / "weights").glob("*.pt"):          # keep plots/csv in the run dir, drop the heavy weights
        p.unlink()
    info = {"mod": mod, "arch": arch, "fold": fold, "smoke": C.SMOKE, "weights": str(cd / "best.pt"),
            "ckpt_select": sel, "selected_from": w.name,
            "selected_epoch": (summ.get("last", {}) if w.name == "last.pt" else summ.get("best", {})).get("epoch"),
            **info, "results": summ}
    C.mark_done(train_stage(mod, arch, fold), info)
    C.write_json(cd / "train_info.json", info)
    print(f"[stage2_detect] trained {mod}_{arch} f{fold}: using {w.name} | val best {json.dumps(summ.get('best', {}))}"
          f" | val last {json.dumps(summ.get('last', {}))}")


def train(mod: str, arch: str, fold: int, args):
    st = train_stage(mod, arch, fold)
    if C.is_done(st) and (ckpt_dir(mod, arch, fold) / "best.pt").exists() and not args.force:
        print(f"[stage2_detect] {st} done -> skip")
        return
    yaml_p = D.build_dataset(mod, arch, fold, workers=args.workers)
    targs = train_args(mod, arch, fold, yaml_p, args.epochs)
    rd = run_dir(mod, arch, fold)
    import torch
    from ultralytics import YOLO
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model = None
    with C.timed(f"stage2/train {mod}_{arch} f{fold} ({targs['epochs']} ep, {targs['imgsz']}px, b{targs['batch']})"):
        last = rd / "weights" / "last.pt"
        if _run_complete(rd, targs["epochs"]) and not args.force:
            print(f"[stage2_detect] run dir {rd} already complete -> finalize only")
        elif last.exists() and not args.force:
            print(f"[stage2_detect] resuming {last}")
            model = YOLO(str(last))
            model.train(resume=True)
        else:
            if rd.exists():
                shutil.rmtree(rd)
            model = YOLO(str(C.MODELS / model_cfg(mod, arch)["weights"]))
            if args.stop_after:
                # timing probe with the REAL schedule (warmup/mosaic/optimizer depend on `epochs`): stop early
                def _stop(tr, n=int(args.stop_after)):
                    if tr.epoch + 1 >= n:
                        tr.stop = True
                model.add_callback("on_train_epoch_end", _stop)
            model.train(**targs)
    per_class = per_class_metrics(getattr(model, "trainer", None), C.CLASS_NAMES[mod]) if model else {}
    info = {"wall_sec": round(time.time() - t0, 1), "epochs": targs["epochs"], "imgsz": targs["imgsz"],
            "stopped_after": args.stop_after,
            "val_per_class_best": per_class,
            "batch": targs["batch"], "peak_vram_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
            "dataset": C.read_json(D.dataset_dir(mod, arch, fold) / "DONE.json").get("stats")}
    finalize_train(mod, arch, fold, rd, info)


# ============================================================================ inference
@contextmanager
def multilabel_nms(enabled: bool = True):
    """Temporarily make Ultralytics' predictor NMS multi-label (every class above conf per anchor)."""
    from ultralytics.utils import nms
    orig = nms.non_max_suppression
    if enabled:
        def wrapped(*a, **k):
            k["multi_label"] = True
            return orig(*a, **k)
        nms.non_max_suppression = wrapped
    try:
        yield
    finally:
        nms.non_max_suppression = orig


def simplify_contour(pts: np.ndarray, max_pts: int = MAX_RAW_PTS) -> np.ndarray:
    c = pts.reshape(-1, 1, 2).astype(np.float32)
    if len(c) <= max_pts:
        return pts
    peri = cv2.arcLength(c, True)
    eps = max(0.5, 0.002 * peri)
    for _ in range(40):
        ap = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(ap) <= max_pts:
            return ap.astype(np.float64)
        eps *= 1.4
    return cv2.convexHull(c).reshape(-1, 2).astype(np.float64)[:max_pts]


def _box_quad(b) -> np.ndarray:
    x0, y0, x1, y1 = [float(v) for v in b]
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


def _seg_post(job):
    """CPU post-processing of one image's seg detections: box-local masks -> (stem, tta, cls, conf, quad, contour)."""
    cv2.setNumThreads(1)
    stem, tta, dets = job
    out = []
    for x0, y0, m, conf, cls, box in dets:
        quad, raw = None, None
        if m is not None and m.size and m.any():
            cnts, _ = cv2.findContours(np.ascontiguousarray(m, dtype=np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                c = max(cnts, key=cv2.contourArea)
                if cv2.contourArea(c) >= 4 and len(c) >= 3:
                    pts = c.reshape(-1, 2).astype(np.float64) + [x0 + 0.5, y0 + 0.5]
                    quad = C.offset_poly(C.quad_from_points(pts), 0.5)
                    raw = simplify_contour(pts)
        if quad is None:                      # tiny / empty mask: the detection box is the best estimate
            quad = _box_quad(box)
        out.append((stem, tta, int(cls), float(conf), C.order_quad(quad), raw))
    return out


def _flip_quads(q: np.ndarray, W: int) -> np.ndarray:
    q = q.copy()
    q[..., 0] = W - q[..., 0]
    return q


def infer(mod: str, arch: str, fold: int, which: str, args):
    """which = 'oof' (fold-val images) | 'test' (all test images)."""
    st = infer_stage(mod, arch, fold, which)
    pp = part_path(which, mod, arch, fold)
    if C.is_done(st) and pp.exists() and not args.force:
        print(f"[stage2_detect] {st} done -> skip")
        return
    w = ckpt_dir(mod, arch, fold) / "best.pt"
    if not w.exists():
        raise FileNotFoundError(f"{w} missing - run --steps train first")
    split = "train" if which == "oof" else "test"
    stems = D.fold_lists(fold)[1] if which == "oof" else D.test_stems()
    s = s2()
    mc = model_cfg(mod, arch)
    bs = int(args.infer_batch or (s["infer_batch"].get(mod, 8) if isinstance(s["infer_batch"], dict)
                                  else s["infer_batch"]))
    names = C.CLASS_NAMES[mod]
    import torch
    from ultralytics import YOLO
    model = YOLO(str(w))
    torch.cuda.reset_peak_memory_stats()
    pred_kw = dict(imgsz=int(mc["imgsz"]), conf=float(s["conf_raw"]), iou=float(s["nms_iou"]),
                   max_det=int(s["max_det"]), quantize=16, verbose=False, device=0)
    if arch == "seg":
        pred_kw["retina_masks"] = True
    rows = []
    t0 = time.time()
    n_det = 0
    with C.timed(f"stage2/infer {which} {mod}_{arch} f{fold} ({len(stems)} imgs x {len(ttas())} tta)"), \
            multilabel_nms(bool(s.get("multi_label", True))), \
            D.spawn_pool(int(args.post_workers or s["post_workers"])) as pool:
        futures = []
        for i in range(0, len(stems), bs):
            chunk = stems[i:i + bs]
            ims = [cv2.imread(str(C.norm_path(split, mod, x)), cv2.IMREAD_COLOR) for x in chunk]   # BGR like training
            for x, im in zip(chunk, ims):
                if im is None:
                    raise FileNotFoundError(C.norm_path(split, mod, x))
            for tta in ttas():
                inp = ims if tta == "none" else [np.ascontiguousarray(im[:, ::-1]) for im in ims]
                res = model.predict(inp, batch=len(inp), **pred_kw)
                for stem, im, r in zip(chunk, ims, res):
                    H, W = im.shape[:2]
                    if arch == "obb":
                        if r.obb is None or len(r.obb) == 0:
                            continue
                        q = r.obb.xyxyxyxy.cpu().numpy().astype(np.float64)
                        cf = r.obb.conf.cpu().numpy()
                        cl = r.obb.cls.cpu().numpy().astype(int)
                        if tta == "hflip":
                            q = _flip_quads(q, W)
                        for k in range(len(q)):
                            rows.append((stem, tta, int(cl[k]), float(cf[k]), C.order_quad(q[k]), None))
                        n_det += len(q)
                    else:
                        if r.boxes is None or len(r.boxes) == 0:
                            continue
                        cf = r.boxes.conf.cpu().numpy()
                        cl = r.boxes.cls.cpu().numpy().astype(int)
                        bx = r.boxes.xyxy.cpu().numpy().astype(np.float64)
                        dets = []
                        crops = list(r.masks.numpy().crops()) if r.masks is not None else [None] * len(cf)
                        for k in range(len(cf)):
                            b = bx[k].copy()
                            if crops[k] is None:
                                x0 = y0 = 0
                                m = None
                            else:
                                (x0, y0, x1, y1), m = crops[k]
                                m = np.asarray(m, dtype=bool)
                            if tta == "hflip":
                                b = np.array([W - b[2], b[1], W - b[0], b[3]])
                                if m is not None:
                                    x0 = W - x1
                                    m = m[:, ::-1]
                            dets.append((int(x0), int(y0), None if m is None else np.ascontiguousarray(m),
                                         float(cf[k]), int(cl[k]), b))
                        n_det += len(dets)
                        futures.append(pool.submit(_seg_post, (stem, tta, dets)))
            # bound memory: drain finished post-processing jobs
            keep = []
            for f in futures:
                if f.done():
                    rows.extend(f.result())
                else:
                    keep.append(f)
            futures = keep
            if (i // bs) % 10 == 0:
                print(f"   {which} {mod}_{arch} f{fold}: {min(i + bs, len(stems))}/{len(stems)} imgs "
                      f"{time.time() - t0:.0f}s dets={n_det}", flush=True)
        for f in futures:
            rows.extend(f.result())
    df = _rows_to_df(rows, split, mod, fold, arch, names)
    _write_part(df, pp)
    merge_parts(which)
    info = {"images": len(stems), "rows": int(len(df)), "sec": round(time.time() - t0, 1),
            "ms_per_img_tta": round(1000 * (time.time() - t0) / max(1, len(stems) * len(ttas())), 1),
            "peak_vram_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "per_label": df["label"].value_counts().to_dict(), "conf_raw": s["conf_raw"],
            "multi_label": bool(s.get("multi_label", True)), "ttas": ttas(), "smoke": C.SMOKE}
    C.mark_done(st, info)
    print(f"[stage2_detect] {st}: {json.dumps(info)}")


def _rows_to_df(rows, split, mod, fold, arch, names):
    import pandas as pd
    recs = []
    for stem, tta, cls, conf, quad, raw in rows:
        recs.append((C.key_of(split, mod, stem), split, mod, stem, int(fold), arch, tta, names[cls], float(conf),
                     C.poly_to_json(quad), None if raw is None else C.poly_to_json(raw)))
    df = pd.DataFrame(recs, columns=RAW_COLS)
    if len(df):
        df = df.sort_values(["key", "tta", "conf"], ascending=[True, True, False], kind="stable")
    return df.reset_index(drop=True)


def _schema():
    import pyarrow as pa
    return pa.schema([("key", pa.string()), ("split", pa.string()), ("mod", pa.string()), ("stem", pa.string()),
                      ("fold", pa.int64()), ("arch", pa.string()), ("tta", pa.string()), ("label", pa.string()),
                      ("conf", pa.float64()), ("poly", pa.string()), ("raw_poly", pa.string())])


def _write_part(df, path: Path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    path.parent.mkdir(parents=True, exist_ok=True)
    t = pa.Table.from_pandas(df[RAW_COLS], schema=_schema(), preserve_index=False)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(t, tmp)
    os.replace(tmp, path)


def merge_parts(which: str):
    """Rebuild <oof|test_preds>/det_raw_polys.parquet from every part present (locked + atomic)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    pdir = parts_dir(which)
    with D.file_lock(pdir / ".merge.lock"):
        files = sorted(pdir.glob("*.parquet"))
        if not files:
            return
        t = pa.concat_tables([pq.read_table(f).cast(_schema()) for f in files])
        out = merged_path(which)
        tmp = out.with_name(out.name + ".tmp")
        pq.write_table(t, tmp)
        os.replace(tmp, out)
    print(f"[stage2_detect] merged {len(files)} parts -> {merged_path(which)} ({t.num_rows} rows)")


# ============================================================================ CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mod", default="EO", help="EO | IR | EO,IR")
    ap.add_argument("--arch", default="seg", help="seg | obb | seg,obb")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--force", action="store_true", help="redo the selected steps even if done")
    ap.add_argument("--epochs", type=int, default=None,
                    help="override cfg epochs (smoke/debug only: Ultralytics derives warmup (min(3, epochs-1) epochs), "
                         "close_mosaic and the auto optimizer from it; epochs=1 means NO warmup)")
    ap.add_argument("--stop-after", type=int, default=None,
                    help="timing probe: train with the real cfg schedule but stop after N epochs")
    ap.add_argument("--workers", type=int, default=12, help="CPU workers for the data step")
    ap.add_argument("--infer-batch", type=int, default=None)
    ap.add_argument("--post-workers", type=int, default=None)
    args = ap.parse_args()
    mods = D._parse_list(args.mod, C.MODS)
    archs = D._parse_list(args.arch, ARCHS)
    folds = [int(x) for x in D._parse_list(args.folds)]
    steps = D._parse_list(args.steps, STEPS)
    C.seed_everything(int(C.cfg().get("seed", 2026)))
    print(f"[stage2_detect] PLAN={C.PLAN} SMOKE={C.SMOKE} mods={mods} archs={archs} folds={folds} steps={steps}")
    for fold in folds:
        for mod in mods:
            for i, arch in enumerate(archs):
                if "data" in steps:              # extras are shared by seg/obb: regenerate them once under --force
                    D.build_dataset(mod, arch, fold, workers=args.workers, force=args.force,
                                    force_extras=args.force and i == 0)
                if "train" in steps:
                    train(mod, arch, fold, args)
                if "infer_oof" in steps:
                    infer(mod, arch, fold, "oof", args)
                if "infer_test" in steps:
                    infer(mod, arch, fold, "test", args)


if __name__ == "__main__":
    main()
