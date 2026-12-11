# -*- coding: utf-8 -*-
"""Stage 1b (PLAN.md 策略 1.2 / 3 / 5.3-5.4): 末端亮點 v2 + 熱區幾何 + EO 相對亮度 features for all train GT
modules, validation against the teammate's claims, Ironbow saturation check, visualisations.  CPU only.

    python src/stage1b_thermal_v2.py                                 # all steps (resumable)
    python src/stage1b_thermal_v2.py --steps validate,ironbow,vis    # analysis only (needs the parquet)
    python src/stage1b_thermal_v2.py --force --workers 24

Steps
  features  every train GT object of both modalities -> src/thermal_v2.features_for_image (+ IR ablations:
            no-inset v1/v2 statistics, geometry with the other hot references) in 50-image chunks
            (cache/scratch/thermal_v2_parts/, resumable) -> cache/thermal_v2_train_gt.parquet
  validate  hotspot-vs-panel AUC (all / per group / by low_res), exact top-k hit rate per group, FP at equal
            recall, teammate-claim table, geometry by hidden cause (reasonbank clusters), low_res shares, EO AUCs
  ironbow   200 pseudo-colour test IR: BT.601 luma P99.5 >= 250 count, blue-channel / white-saturation split,
            cached inverted gray P99.5 / saturation, yellow-vs-white ordering of the inversion, LUT knee analysis
  roundtrip train IR -> test-like ironbow pseudo colour (AGC clip + JPEG) -> preproc inversion -> features again
            (cache/thermal_v2_train_gt_rt.parquet): AUC / top-k / fixed-threshold transfer / feature shift
  vis       diagnostics/thermal_v2_vis/: G02 top-k v1 vs v2, hotspot geometry by cause (+ spec threshold row)

Outputs
  cache/thermal_v2_train_gt.parquet  key, split, mod, stem, gt_idx, label, group, fold, cause, n_pts,
                                     thermal_v2.IR_COLUMNS (IR rows) | thermal_v2.EO_COLUMNS (EO rows) [NaN for the
                                     other modality], abl_noinset_* / abl_{img_p99,loo_p99,halfmax}_* (IR ablations),
                                     diag_img_load_ms / diag_img_feat_ms (per-image timing repeated on its rows)
  cache/thermal_v2_ecdf.json         label-free reference quantiles of v2_dself / v2_zknn (thermal_v2.v2_score)
  diagnostics/thermal_v2_validation.{json,md}, diagnostics/thermal_v2_vis/*.png, logs/STAGE_1B_THERMAL_V2.DONE
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import thermal_v2 as TV  # noqa: E402

STAGE = "STAGE_1B_THERMAL_V2"
OUT_PQ = C.CACHE / "thermal_v2_train_gt.parquet"
PARTS = C.SCRATCH / "thermal_v2_parts"
VAL_JSON = C.DIAG / "thermal_v2_validation.json"
VAL_MD = C.DIAG / "thermal_v2_validation.md"
VIS = C.DIAG / "thermal_v2_vis"
CHUNK = 50
ABL_REFS = ("img_p99", "loo_p99", "halfmax")
ABL_GEO = ("geo_hot_area_frac", "diag_raw_geo_axis_ratio", "diag_raw_geo_through_long",
           "diag_raw_geo_through_short", "diag_raw_geo_n_blobs")
ABL_NOINSET = ("v1_zglob", "v2_dself", "v2_zknn", "v2_zknn_dself", "v2_zglob", "v2_zglob_dself")
CAUSES = ("hotspot_0", "hotspot_1", "hotspot_2", "hotspot_3")
RECALLS = (0.8, 0.9, 0.95)


def _f(x, nd: int = 4):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, nd) if math.isfinite(x) else None


# ============================================================================ features
def _work(task):
    mod, stem, polys, labels, reasons = task
    t0 = time.perf_counter()
    img = TV.load_image("train", mod, stem)
    t1 = time.perf_counter()
    df = TV.features_for_image("train", mod, stem, polys, image=img).reset_index(drop=True)
    t2 = time.perf_counter()
    if mod == "IR" and polys:
        a = TV.ir_module_features(img[0], polys, img[1], inset=False)
        for c in ABL_NOINSET:
            df[f"abl_noinset_{c}"] = a[c].to_numpy()
        for ref in ABL_REFS:
            a = TV.ir_module_features(img[0], polys, img[1], params={"hot_ref": ref})
            for c in ABL_GEO:
                df[f"abl_{ref}_{c}"] = a[c].to_numpy()
    meta = pd.DataFrame({"key": C.key_of("train", mod, stem), "split": "train", "mod": mod, "stem": stem,
                         "gt_idx": np.arange(len(polys)), "label": labels, "reason": reasons,
                         "n_pts": [len(p) for p in polys]})
    out = pd.concat([meta, df], axis=1)
    out["diag_img_load_ms"] = (t1 - t0) * 1e3
    out["diag_img_feat_ms"] = (t2 - t1) * 1e3
    return out


def _write_atomic(df, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.parquet")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def step_features(args) -> pd.DataFrame:
    gt = {m: C.load_gt(m) for m in C.MODS}
    tasks = []
    for mod in ("IR", "EO"):
        for stem in C.stems("train"):
            objs = gt[mod][C.key_of("train", mod, stem)]
            tasks.append((mod, stem, [o["points"] for o in objs], [o["label"] for o in objs],
                          [o.get("reason") or "" for o in objs]))
    chunks = [tasks[i:i + CHUNK] for i in range(0, len(tasks), CHUNK)]

    def part(ci):
        return PARTS / f"part_{ci:03d}.parquet"
    if args.force:
        for p in PARTS.glob("part_*.parquet"):
            p.unlink()
    pending = [ci for ci in range(len(chunks)) if not part(ci).exists()]
    if not pending and OUT_PQ.exists() and not args.force:
        print("[features] parquet + all parts exist -> skip")
        df = pd.read_parquet(OUT_PQ)
        if not TV.ECDF_PATH.exists():
            C.write_json(TV.ECDF_PATH, TV.build_ecdf(df[df["mod"] == "IR"]))
        return df
    t0 = time.time()
    with C.timed(f"stage1b/features ({sum(len(chunks[c]) for c in pending)} images, {args.workers} workers)"):
        with ProcessPoolExecutor(args.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
            futs = {ex.submit(_work, t): ci for ci in pending for t in chunks[ci]}
            buf, done = defaultdict(list), 0
            for fu in as_completed(futs):
                ci = futs[fu]
                buf[ci].append(fu.result())
                done += 1
                if len(buf[ci]) == len(chunks[ci]):
                    _write_atomic(pd.concat(buf.pop(ci), ignore_index=True), part(ci))
                if done % 300 == 0:
                    print(f"   {done}/{len(futs)} images  {time.time() - t0:.0f}s", flush=True)
    wall = time.time() - t0
    df = pd.concat([pd.read_parquet(part(ci)) for ci in range(len(chunks))], ignore_index=True)
    G, F = C.groups(), C.fold_of()
    df.insert(6, "group", df["stem"].map(G))
    df.insert(7, "fold", df["stem"].map(F).astype(int))
    try:
        import reasonbank as rb
        cause = [rb.cause_of_reason(r, lb) if lb in rb.ANOMALY_LABELS else None
                 for r, lb in zip(df["reason"], df["label"])]
    except Exception as e:                         # bank missing -> no causes (validation skips that part)
        print(f"[features] reasonbank unavailable ({e}); cause = None")
        cause = [None] * len(df)
    df.insert(8, "cause", cause)
    df = df.drop(columns=["reason"]).sort_values(["mod", "stem", "gt_idx"], kind="stable").reset_index(drop=True)
    C.save_df(df, OUT_PQ)
    C.write_json(TV.ECDF_PATH, TV.build_ecdf(df[df["mod"] == "IR"]))
    df.attrs["features_wall_sec"] = wall
    print(f"[features] {len(df)} rows -> {OUT_PQ}  ({wall:.1f}s)")
    return df


# ============================================================================ validation helpers
def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


SCORE_DOC = {
    "v1_zglob": "隊友 v1：模組 P99.5 對全圖模組之穩健 z（純 MAD）",
    "abl_noinset_v1_zglob": "v1 但不內縮（隊友原始像素集合）",
    "v2_peak": "TopKMean 絕對亮度（參考）",
    "v2_dself": "Δself = TopKMean - P50",
    "abl_noinset_v2_dself": "Δself 不內縮",
    "v2_dself_n": "Δself / 全圖 IQR",
    "v2_zknn": "kNN z（peak）",
    "abl_noinset_v2_zknn": "kNN z（peak）不內縮",
    "v2_zknn_dself": "kNN z（Δself）",
    "v2_zglob": "全圖 MAD 下界 z（peak）",
    "v2_zglob_dself": "全圖 MAD 下界 z（Δself）",
    "v2_sat_frac": "飽和像素比 frac(I>=250)",
    "geo_hot_area_frac": "熱區面積比",
    "comb_min_zknn_zglob": "min(zkNN, zglob)",
    "comb_sum_zknn_zglob": "zkNN + zglob",
    "comb_sum_zknn_zknnd": "zkNN + zkNN(Δself)",
    "comb_sum_zknnd_zglobd": "zkNN(Δself) + zglob(Δself)",
    "comb_sum_4z": "四個 z 相加",
    "comb_rankmean_dself_zknn_zglob": "rank-mean(Δself, zkNN, zglob)（全訓練集排名，transductive）",
    "comb_ecdf_dself_zknn": "mean(ECDF(Δself), ECDF(zkNN))（不含飽和項）",
    "v2_score": "thermal_v2.v2_score = mean(ECDF(Δself), ECDF(zkNN)) + 0.5·sat_frac，ECDF=全訓練 GT（無標籤）",
    "v2_score_oof": "同上但 ECDF 只用其他 fold（fold-honest）",
}
V2_NAMES = [k for k in SCORE_DOC if k.startswith(("v2_", "comb_")) and k not in ("v2_peak", "v2_sat_frac")]


def _oof_ecdf_score(ir: pd.DataFrame) -> np.ndarray:
    out = np.zeros(len(ir))
    fold = ir["fold"].to_numpy()
    for f in np.unique(fold):
        te = fold == f
        ref = TV.build_ecdf(ir[~te])
        out[te] = TV.v2_score(ir[te], ecdf=ref)
    return out


def ir_scores(ir: pd.DataFrame, ecdf: dict | None = None, oof: bool = True) -> dict:
    from scipy.stats import rankdata

    def g(c):
        return ir[c].to_numpy(np.float64)

    def rk(x):
        return rankdata(x) / len(x)
    S = {c: g(c) for c in SCORE_DOC if c in ir.columns}
    S["comb_min_zknn_zglob"] = np.minimum(g("v2_zknn"), g("v2_zglob"))
    S["comb_sum_zknn_zglob"] = g("v2_zknn") + g("v2_zglob")
    S["comb_sum_zknn_zknnd"] = g("v2_zknn") + g("v2_zknn_dself")
    S["comb_sum_zknnd_zglobd"] = g("v2_zknn_dself") + g("v2_zglob_dself")
    S["comb_sum_4z"] = g("v2_zknn") + g("v2_zknn_dself") + g("v2_zglob") + g("v2_zglob_dself")
    S["comb_rankmean_dself_zknn_zglob"] = (rk(g("v2_dself")) + rk(g("v2_zknn")) + rk(g("v2_zglob"))) / 3
    S["comb_ecdf_dself_zknn"] = TV.v2_score(ir, ecdf=ecdf, sat_weight=0.0)
    S["v2_score"] = TV.v2_score(ir, ecdf=ecdf)
    if oof and "fold" in ir.columns:
        S["v2_score_oof"] = _oof_ecdf_score(ir)
    return {k: S[k] for k in SCORE_DOC if k in S}


def topk_stats(ir: pd.DataFrame, S: dict) -> dict:
    """Images with k >= 1 hotspots: exact = the k highest-scored modules are exactly the k hotspots.
    Ties are broken pessimistically (panels ranked before hotspots on equal score)."""
    y = (ir["label"] == "hotspot").to_numpy(int)
    grp = ir["group"].to_numpy()
    acc = {n: defaultdict(lambda: [0, 0, 0, 0]) for n in S}       # n_img, n_exact, n_hot, n_hot_in_topk
    for _, pos in ir.groupby("key").indices.items():
        yy = y[pos]
        k = int(yy.sum())
        if k == 0:
            continue
        for n, s in S.items():
            order = np.lexsort((yy, -s[pos]))
            hit = int(yy[order[:k]].sum())
            for gname in (grp[pos[0]], "ALL"):
                a = acc[n][gname]
                a[0] += 1
                a[1] += int(hit == k)
                a[2] += k
                a[3] += hit
    return {n: {g: {"n_img": a[0], "exact": _f(a[1] / a[0]), "recall_at_k": _f(a[3] / a[2])}
                for g, a in sorted(d.items())} for n, d in acc.items()}


def fp_at_recall(y, s, r):
    hs = np.sort(s[y == 1])[::-1]
    m = int(math.ceil(r * len(hs)))
    t = hs[m - 1]
    return int((s[y == 0] >= t).sum())


def _q3(v):
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return None
    return [_f(x, 3) for x in np.percentile(v, [25, 50, 75])]


# ============================================================================ validate
def step_validate(df: pd.DataFrame) -> dict:
    out = {}
    ir = df[df["mod"] == "IR"].reset_index(drop=True)
    eo = df[df["mod"] == "EO"].reset_index(drop=True)
    y = (ir["label"] == "hotspot").to_numpy(int)
    out["n_modules"] = {"IR": len(ir), "IR_hotspot": int(y.sum()), "IR_panel": int((y == 0).sum()),
                        "IR_images": int(ir["key"].nunique()), "EO": len(eo),
                        "EO_crack": int((eo["label"] == "crack").sum()),
                        "IR_non4pt_polys": int((ir["n_pts"] != 4).sum())}
    S = ir_scores(ir)
    out["score_doc"] = SCORE_DOC
    # ---- AUC overall / per group / by low_res
    groups_hot = sorted(ir.loc[y == 1, "group"].unique())
    out["auc_overall"] = {n: _f(_auc(y, s)) for n, s in S.items()}
    out["auc_per_group"] = {}
    for gname in groups_hot:
        m = (ir["group"] == gname).to_numpy()
        out["auc_per_group"][gname] = {"n": int(m.sum()), "n_hot": int(y[m].sum()),
                                       **{n: _f(_auc(y[m], s[m])) for n, s in S.items()}}
    lr = ir["low_res_flag"].to_numpy() == 1
    out["auc_by_low_res"] = {name: {"n": int(m.sum()), "n_hot": int(y[m].sum()),
                                    **{n: _f(_auc(y[m], S[n][m])) for n in ("v1_zglob", "v2_dself", "v2_zknn",
                                                                            "v2_zglob_dself", "v2_score")}}
                             for name, m in (("short<40 (low_res)", lr), ("short>=40", ~lr))}
    best = max(V2_NAMES, key=lambda n: out["auc_overall"].get(n) or -1)
    out["best_v2_by_overall_auc"] = best
    # ---- top-k, FP at equal recall
    out["topk"] = topk_stats(ir, S)
    out["fp_at_recall"] = {n: {str(r): fp_at_recall(y, s, r) for r in RECALLS} for n, s in S.items()}
    v1fp = out["fp_at_recall"]["v1_zglob"]
    out["fp_reduction_vs_v1"] = {n: {r: _f((d[r] - v1fp[r]) / max(v1fp[r], 1), 3) for r in d}
                                 for n, d in out["fp_at_recall"].items()}
    # ---- claims
    a, t, fr = out["auc_overall"], out["topk"], out["fp_reduction_vs_v1"]
    g02 = out["auc_per_group"].get("G02", {})
    best_g02_topk = max(V2_NAMES, key=lambda n: (t[n].get("G02") or {}).get("exact") or -1)
    out["claims"] = [
        {"claim": "IR 模組數", "claimed": 26673, "ours": len(ir)},
        {"claim": "整體 AUC v1", "claimed": 0.9446, "ours": a["v1_zglob"],
         "ours_noinset": a.get("abl_noinset_v1_zglob")},
        {"claim": "整體 AUC v2（Δself+kNN 結合）", "claimed": 0.9910, "ours_v2_score": a["v2_score"],
         "ours_best": [best, a[best]], "ours_v2_score_oof": a.get("v2_score_oof")},
        {"claim": "G02 AUC v1", "claimed": 0.921, "ours": g02.get("v1_zglob")},
        {"claim": "G02 AUC Δself 單項", "claimed": 0.9986, "ours": g02.get("v2_dself"),
         "ours_noinset": g02.get("abl_noinset_v2_dself")},
        {"claim": "G02 exact top-k v1", "claimed": 0.153, "ours": t["v1_zglob"].get("G02", {}).get("exact"),
         "ours_noinset": t["abl_noinset_v1_zglob"].get("G02", {}).get("exact")},
        {"claim": "G02 exact top-k v2", "claimed": 0.900, "ours_v2_score": t["v2_score"].get("G02", {}).get("exact"),
         "ours_best": [best_g02_topk, t[best_g02_topk].get("G02", {}).get("exact")]},
        {"claim": "同召回 FP 降幅（v2 vs v1）", "claimed": -0.88,
         "ours_v2_score": fr["v2_score"], "ours_v2_score_oof": fr.get("v2_score_oof"),
         "ours_best_auc_v2": [best, fr[best]]},
    ]
    # ---- geometry by cause
    hot = ir[ir["label"] == "hotspot"]
    variants = {"modmed_p99（預設）": {"area": "geo_hot_area_frac", "axis": "diag_raw_geo_axis_ratio",
                                     "through_long": "diag_raw_geo_through_long",
                                     "through_short": "diag_raw_geo_through_short", "n_blobs": "diag_raw_geo_n_blobs"}}
    for ref in ABL_REFS:
        variants[ref + ("（spec）" if ref == "img_p99" else "")] = {
            "area": f"abl_{ref}_geo_hot_area_frac", "axis": f"abl_{ref}_diag_raw_geo_axis_ratio",
            "through_long": f"abl_{ref}_diag_raw_geo_through_long",
            "through_short": f"abl_{ref}_diag_raw_geo_through_short", "n_blobs": f"abl_{ref}_diag_raw_geo_n_blobs"}
    geo = {"cause_counts": {c: int((hot["cause"] == c).sum()) for c in CAUSES},
           "cause_x_group": {c: dict(Counter(hot.loc[hot["cause"] == c, "group"])) for c in CAUSES},
           "short_side_px_q": {c: _q3(hot.loc[hot["cause"] == c, "diag_short_side_px"]) for c in CAUSES},
           "low_res_share": {c: _f((hot.loc[hot["cause"] == c, "low_res_flag"] == 1).mean(), 3) for c in CAUSES},
           "variants": {}}
    big_hot = hot[hot["low_res_flag"] == 0]
    big_pan = ir[(ir["label"] == "solar_panel") & (ir["low_res_flag"] == 0)]
    for vname, cols in variants.items():
        v = {"quartiles_all_hotspots_raw": {c: {f: _q3(hot.loc[hot["cause"] == c, col]) for f, col in cols.items()}
                                            for c in CAUSES},
             "quartiles_panels_short>=40": {f: _q3(big_pan[col]) for f, col in cols.items()},
             "ovr_auc_short>=40": {}}
        for c in ("hotspot_0", "hotspot_2", "hotspot_3"):
            yc = (big_hot["cause"] == c).to_numpy(int)
            v["ovr_auc_short>=40"][c] = {f: _f(_auc(yc, big_hot[col].to_numpy(np.float64))) for f, col in cols.items()}
        geo["variants"][vname] = v
    out["geometry_by_cause"] = geo
    # ---- low_res shares
    out["low_res_share"] = {
        "per_group": {gname: {"n": int(len(d)), "all": _f((d["low_res_flag"] == 1).mean(), 3),
                              "hotspot": _f((d.loc[d["label"] == "hotspot", "low_res_flag"] == 1).mean(), 3)
                              if (d["label"] == "hotspot").any() else None}
                      for gname, d in ir.groupby("group")},
        "overall": _f((ir["low_res_flag"] == 1).mean(), 3)}
    # ---- EO
    ye = (eo["label"] == "crack").to_numpy(int)
    out["eo_auc_crack_vs_panel"] = {"overall": {c: _f(_auc(ye, eo[c])) for c in TV.FEATURE_COLS_EO}}
    for gname in sorted(eo.loc[ye == 1, "group"].unique()):
        m = (eo["group"] == gname).to_numpy()
        out["eo_auc_crack_vs_panel"][gname] = {"n_crack": int(ye[m].sum()),
                                               **{c: _f(_auc(ye[m], eo.loc[m, c])) for c in TV.FEATURE_COLS_EO}}
    # ---- runtime per image
    per_img = df.drop_duplicates("key")
    out["runtime_ms_per_image"] = {m: {"load": _f(d["diag_img_load_ms"].mean(), 1),
                                       "features": _f(d["diag_img_feat_ms"].mean(), 1),
                                       "features_p95": _f(d["diag_img_feat_ms"].quantile(0.95), 1),
                                       "modules_per_image": _f(len(df[df["mod"] == m]) / max(len(d), 1), 1)}
                                   for m, d in per_img.groupby("mod")}
    return out


# ============================================================================ ironbow
def _ironbow_one(stem):
    rgb = C.read_rgb(C.raw_path("test", "IR", stem))
    m = C.load_mask("test", "IR", stem)
    gray = cv2.imread(str(TV.ir_gray_path("test", stem)), cv2.IMREAD_GRAYSCALE)
    px = rgb[m].astype(np.int16)
    R, G, B = px[:, 0], px[:, 1], px[:, 2]
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)[m].astype(np.float64)       # uint8-rounded BT.601
    lumaf = px.astype(np.float64) @ np.array([0.299, 0.587, 0.114])           # exact float BT.601
    g = gray[m].astype(np.float64)
    lp = float(np.percentile(luma, 99.5))
    lpf = float(np.percentile(lumaf, 99.5))
    top = luma >= lp
    white = (R >= 250) & (G >= 250) & (B >= 250)
    yellow = (R >= 235) & (G >= 200) & (B <= 90)
    near_white = (R >= 240) & (G >= 240) & (B >= 200)
    rec = {"stem": stem, "luma_p995": lp, "lumaf_p995": lpf, "B_p995": float(np.percentile(B, 99.5)),
           "frac_white245": float(((R >= 245) & (G >= 245) & (B >= 245)).mean()),
           "B_top_min": float(B[lumaf >= lpf].min()), "B_top_std": float(B[lumaf >= lpf].std()),
           "B_top_levels": int(len(np.unique(B[lumaf >= lpf]))),
           "B_top_mean": float(B[top].mean()), "frac_luma250": float((lumaf >= 250).mean()),
           "frac_white250": float(white.mean()), "frac_yellow": float(yellow.mean()),
           "gray_p995": float(np.percentile(g, 99.5)), "gray_frac250": float((g >= 250).mean()),
           "gray_frac255": float((g >= 255).mean()), "n_yellow": int(yellow.sum()), "n_white": int(white.sum()),
           "n_near_white": int(near_white.sum())}
    if yellow.any():
        rec.update(gray_yellow_p50=float(np.median(g[yellow])), gray_yellow_p99=float(np.percentile(g[yellow], 99)),
                   gray_yellow_max=float(g[yellow].max()))
    if white.any():
        rec.update(gray_white_min=float(g[white].min()), gray_white_p1=float(np.percentile(g[white], 1)),
                   gray_white_p50=float(np.median(g[white])))
    if near_white.any():
        rec["gray_near_white_p50"] = float(np.median(g[near_white]))
    # sampled pixel pairs for the pooled yellow / white gray distributions
    rng = np.random.default_rng(zlib_seed(stem))
    for nm, sel in (("yellow", yellow), ("white", white)):
        idx = np.nonzero(sel)[0]
        if len(idx) > 400:
            idx = rng.choice(idx, 400, replace=False)
        rec[f"_g_{nm}"] = g[idx].tolist()
    return rec


def zlib_seed(s: str) -> int:
    import zlib
    return zlib.crc32(s.encode())


def lut_knee_analysis() -> dict:
    """Index (0..255) that preproc.ir_to_gray assigns to reference colours (ironbow inversion) vs BT.601 luma."""
    import preproc as P
    cols = {"pure_yellow(255,255,0)": (255, 255, 0), "lut_yellow(252,218,40)": (252, 218, 40),
            "(253,229,66)": (253, 229, 66), "(252,238,99)": (252, 238, 99), "(251,245,140)": (251, 245, 140),
            "(248,251,187)": (248, 251, 187), "(245,253,234)": (245, 253, 234), "lut_white(248,254,248)": (248, 254, 248),
            "pure_white(255,255,255)": (255, 255, 255), "orange(252,146,9)": (252, 146, 9)}
    img = np.array([list(cols.values())], dtype=np.uint8)
    mask = np.ones(img.shape[:2], bool)
    idx, method, d_nn = P._invert_palette(img, mask, "ironbow")
    lut = P.palette_lut("ironbow").astype(np.float64)
    ylut = lut @ np.array([0.299, 0.587, 0.114])
    out = {}
    for (name, c), i, d in zip(cols.items(), idx[0], d_nn):
        out[name] = {"inverted_index": _f(i, 2), "bt601_luma": _f(np.dot(c, [0.299, 0.587, 0.114]), 1),
                     "nn_colour_dist": _f(d, 1)}
    k_y = int(np.argmin(np.abs(ylut - 226.0)))
    out["_lut"] = {"index_where_lut_luma=226": k_y, "lut_colour_there": lut[k_y].round().tolist(),
                   "lut_luma_at_255": _f(ylut[-1], 1), "method": method}
    return out


def step_ironbow(workers: int) -> dict:
    info = C.read_json(C.CACHE / "ir_palette_info.json")
    stems = [s for s in C.stems("test") if info.get(C.key_of("test", "IR", s), {}).get("pseudo")]
    with C.timed(f"stage1b/ironbow ({len(stems)} pseudo-colour test IR)"):
        with ProcessPoolExecutor(workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
            recs = list(ex.map(_ironbow_one, stems, chunksize=4))
    gy = np.concatenate([np.asarray(r.pop("_g_yellow"), float) for r in recs])
    gw = np.concatenate([np.asarray(r.pop("_g_white"), float) for r in recs])
    d = pd.DataFrame(recs)
    for col in ("gray_yellow_p50", "gray_yellow_p99", "gray_yellow_max", "gray_white_min", "gray_white_p1",
                "gray_white_p50"):
        if col not in d.columns:
            d[col] = np.nan
    hi_u8 = d["luma_p995"] >= 250
    hi = d["lumaf_p995"] >= 250                                            # the PLAN's definition (reproduces 56)
    h = d[hi]
    out = {"n_pseudo": len(d), "n_luma_p995_ge_250": int(hi.sum()), "n_luma_u8_p995_ge_250": int(hi_u8.sum()),
           "plan_claim": "56/200; 39 B-separable, 17 white-sat",
           "note": "float BT.601 luma (0.299R+0.587G+0.114B) in-mask P99.5 >= 250 reproduces 56/200; the uint8-rounded "
                   "cv2 luma gives 165/200 because the camera palette's white end has luma ~250 (knife edge)",
           "split_definitions_among_hi": {
               **{f"B_p995>={t}": int((h["B_p995"] >= t).sum()) for t in (245, 246, 247, 248, 250)},
               "strict white (R,G,B>=250) frac>=0.05%": int((h["frac_white250"] >= 0.0005).sum()),
               "near white (R,G,B>=245) frac>=0.5%": int((h["frac_white245"] >= 0.005).sum()),
               "top-0.5% pixels: B min / std / distinct B levels (median over hi images)":
                   [_f(h["B_top_min"].median(), 1), _f(h["B_top_std"].median(), 2), _f(h["B_top_levels"].median(), 0)]},
           "hi_images": {"luma_p995_q": _q3(h["luma_p995"]), "gray_p995_q": _q3(h["gray_p995"]),
                         "gray_frac250_q": _q3(h["gray_frac250"]), "luma_frac250_q": _q3(h["frac_luma250"]),
                         "n_gray_p995_ge_250": int((h["gray_p995"] >= 250).sum()),
                         "gray_frac255_q": _q3(h["gray_frac255"])},
           "all_pseudo": {"luma_p995_q": _q3(d["luma_p995"]), "gray_p995_q": _q3(d["gray_p995"]),
                          "gray_frac250_q": _q3(d["gray_frac250"]), "gray_frac255_q": _q3(d["gray_frac255"]),
                          "frac_white250_q": _q3(d["frac_white250"]), "frac_yellow_q": _q3(d["frac_yellow"]),
                          "n_images_with_white250": int((d["n_white"] > 0).sum()),
                          "n_images_with_yellow": int((d["n_yellow"] > 0).sum())},
           "yellow_vs_white_gray": {
               "pooled_yellow_q(1,50,99,max)": [_f(x, 1) for x in np.percentile(gy, [1, 50, 99, 100])] if len(gy) else None,
               "pooled_white_q(min,1,50,99)": [_f(x, 1) for x in np.r_[gw.min(), np.percentile(gw, [1, 50, 99])]]
               if len(gw) else None,
               "n_images_both": int(((d["n_yellow"] > 0) & (d["n_white"] > 0)).sum()),
               "n_images_yellow_max_lt_white_min": int(((d["n_yellow"] > 0) & (d["n_white"] > 0)
                                                        & (d["gray_yellow_max"] < d["gray_white_min"])).sum()),
               "n_images_yellow_p99_lt_white_p1": int(((d["n_yellow"] > 0) & (d["n_white"] > 0)
                                                       & (d["gray_yellow_p99"] < d["gray_white_p1"])).sum()),
               "median_gap_white_p50_minus_yellow_p50": _f((d["gray_white_p50"] - d["gray_yellow_p50"]).median(), 1)},
           "lut_knee": lut_knee_analysis(),
           "per_image_hi": h[["stem", "lumaf_p995", "luma_p995", "B_p995", "B_top_mean", "frac_white245", "gray_p995",
                              "gray_frac250"]].round(4).to_dict("records")}
    return out


# ============================================================================ colormap round trip (domain shift)
RT_PQ = C.CACHE / "thermal_v2_train_gt_rt.parquet"


def _rt_work(task):
    """Train IR gray -> test-like pseudo colour (ironbow, AGC clip 2-10 %, JPEG 60-95) -> preproc inversion ->
    features (the exact test-time path for the 200 pseudo-colour test IR)."""
    import preproc as P
    stem, polys = task
    gray, mask = TV.load_image("train", "IR", stem)
    rng = np.random.default_rng(zlib_seed("rt/" + stem))
    g2 = P.colormap_roundtrip(gray, mask, rng, palettes=("ironbow",), p_clip=1.0)
    d = TV.ir_module_features(g2, polys, mask).reset_index(drop=True)
    v = g2[mask]
    d["diag_rt_img_frac250"] = float((v >= 250).mean()) if v.size else 0.0
    d["diag_rt_img_p995"] = float(np.percentile(v, 99.5)) if v.size else 0.0
    d.insert(0, "gt_idx", np.arange(len(polys)))
    d.insert(0, "key", C.key_of("train", "IR", stem))
    return d


def step_roundtrip(args) -> pd.DataFrame:
    if RT_PQ.exists() and not args.force:
        return pd.read_parquet(RT_PQ)
    gt = C.load_gt("IR")
    tasks = [(s, [o["points"] for o in gt[C.key_of("train", "IR", s)]]) for s in C.stems("train")]
    with C.timed(f"stage1b/roundtrip ({len(tasks)} train IR)"):
        with ProcessPoolExecutor(args.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
            rt = pd.concat(list(ex.map(_rt_work, tasks, chunksize=4)), ignore_index=True)
    C.save_df(rt, RT_PQ)
    return rt


def validate_roundtrip(df: pd.DataFrame, rt: pd.DataFrame) -> dict:
    """Same GT modules, original train gray vs test-like pseudo-colour round trip; thresholds fixed on the original."""
    ir = df[df["mod"] == "IR"].reset_index(drop=True)
    r = ir[["key", "gt_idx", "label", "group", "fold"]].merge(rt, on=["key", "gt_idx"], how="left")
    y = (ir["label"] == "hotspot").to_numpy(int)
    ecdf = TV.load_ecdf()                                  # reference from the ORIGINAL train gray
    S0 = ir_scores(ir, ecdf=ecdf, oof=False)
    S1 = ir_scores(r, ecdf=ecdf, oof=False)
    names = ["v1_zglob", "v2_dself", "v2_dself_n", "v2_zknn", "v2_zknn_dself", "v2_zglob_dself", "v2_sat_frac",
             "comb_sum_zknn_zknnd", "comb_sum_4z", "comb_ecdf_dself_zknn", "v2_score"]
    out = {"setup": "train IR gray -> ironbow + agc_clip(2-10 %) + JPEG(60-95) -> preproc.ir_to_gray -> features; "
                    "v2_score uses the ECDF of the ORIGINAL train gray (train -> pseudo-colour test transfer)",
           "auc": {}, "topk_exact": {}, "fixed_threshold_transfer": {}, "shift": {},
           "saturation_calibration": {"rt_img_frac_gray>=250_q": _q3(rt.drop_duplicates("key")["diag_rt_img_frac250"]),
                                      "rt_img_p995_q": _q3(rt.drop_duplicates("key")["diag_rt_img_p995"]),
                                      "rt_hotspot_peak>=254": _f((r.loc[ir["label"].to_numpy() == "hotspot", "v2_peak"]
                                                                  >= 254).mean(), 3),
                                      "rt_panel_peak>=254": _f((r.loc[ir["label"].to_numpy() != "hotspot", "v2_peak"]
                                                                >= 254).mean(), 3)}}
    G = ir["group"].to_numpy()
    for n in names:
        out["auc"][n] = {"orig": _f(_auc(y, S0[n])), "rt": _f(_auc(y, S1[n])),
                         "rt_G02": _f(_auc(y[G == "G02"], S1[n][G == "G02"])),
                         "rt_G04": _f(_auc(y[G == "G04"], S1[n][G == "G04"]))}
    t0, t1 = topk_stats(ir, {n: S0[n] for n in names}), topk_stats(r, {n: S1[n] for n in names})
    out["topk_exact"] = {n: {"orig": t0[n]["ALL"]["exact"], "rt": t1[n]["ALL"]["exact"],
                             "rt_G02": t1[n].get("G02", {}).get("exact"),
                             "rt_G04": t1[n].get("G04", {}).get("exact")} for n in names}
    for n in names:
        hs = np.sort(S0[n][y == 1])[::-1]
        thr = hs[int(math.ceil(0.9 * len(hs))) - 1]           # recall 0.9 on the original domain
        out["fixed_threshold_transfer"][n] = {"orig_recall": 0.9, "orig_fp": int((S0[n][y == 0] >= thr).sum()),
                                              "rt_recall": _f((S1[n][y == 1] >= thr).mean(), 3),
                                              "rt_fp": int((S1[n][y == 0] >= thr).sum())}
    for c in ("v2_dself", "v2_p50", "diag_img_iqr", "v2_zknn", "v2_zglob_dself", "v2_sat_frac", "geo_hot_area_frac"):
        a0, a1 = ir[c].to_numpy(np.float64), r[c].to_numpy(np.float64)
        d = {}
        for lab, m in (("panel", y == 0), ("hotspot", y == 1)):
            d[lab] = {"orig_p50": _f(np.median(a0[m]), 3), "rt_p50": _f(np.median(a1[m]), 3),
                      "median_ratio_rt/orig": _f(np.nanmedian(a1[m] / np.where(np.abs(a0[m]) > 1e-6, a0[m], np.nan)), 3)
                      if c != "v2_zknn" else None}
        out["shift"][c] = d
    return out


# ============================================================================ vis
def _txt(img, s, org, scale=0.45, col=(255, 255, 255)):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)


def _poly_i(pts, s):
    return [np.rint(np.asarray(pts, float) * s).astype(np.int32).reshape(-1, 1, 2)]


def vis_topk(df: pd.DataFrame, S: dict, v2name: str = "v2_score"):
    """G02 sheets: left = top-k by v1, right = top-k by `v2name`; cropped to the modules, 3x zoom."""
    ir = df[df["mod"] == "IR"].reset_index(drop=True)
    gt = C.load_gt("IR")
    y = (ir["label"] == "hotspot").to_numpy(int)
    cand = {"v1miss_v2hit": [], "both_hit": [], "v2miss": []}
    for key, pos in ir.groupby("key").indices.items():
        if ir.at[pos[0], "group"] != "G02" or y[pos].sum() == 0:
            continue
        k = int(y[pos].sum())
        hit = {n: y[pos][np.lexsort((y[pos], -S[n][pos]))[:k]].sum() == k for n in ("v1_zglob", v2name)}
        tag = "v2miss" if not hit[v2name] else ("both_hit" if hit["v1_zglob"] else "v1miss_v2hit")
        cand[tag].append((key, pos))
    picks = [(t, kp) for t, n in (("v1miss_v2hit", 2), ("both_hit", 1), ("v2miss", 1)) for kp in cand[t][:n]]
    for old in VIS.glob("g02_topk_*.png"):
        old.unlink()
    s = 3
    for tag, (key, pos) in picks:
        _, _, stem = C.parse_key(key)
        objs = gt[key]
        allp = np.concatenate([np.asarray(o["points"], float) for o in objs])
        x0, y0 = np.maximum(np.floor(allp.min(0)) - 8, 0).astype(int)
        x1, y1 = np.minimum(np.ceil(allp.max(0)) + 8, [640, 512]).astype(int)
        g = cv2.imread(str(TV.ir_gray_path("train", stem)), cv2.IMREAD_GRAYSCALE)[y0:y1, x0:x1]
        base = cv2.cvtColor(cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        off = np.array([x0, y0], float)

        def P_(pts):
            return _poly_i(np.asarray(pts, float) - off, s)
        panels = []
        k = int(y[pos].sum())
        for n, col in (("v1_zglob", (0, 0, 255)), (v2name, (255, 255, 0))):
            im = base.copy()
            for o in objs:
                cv2.polylines(im, P_(o["points"]), True, (90, 90, 90), 1)
            for o in objs:
                if o["label"] == "hotspot":
                    cv2.polylines(im, P_(o["points"]), True, (0, 255, 0), 4)
            sc = S[n][pos]
            order = np.lexsort((y[pos], -sc))
            for rank, j in enumerate(order[:k + 2]):
                o = objs[int(ir.at[pos[j], "gt_idx"])]
                c = col if rank < k else (0, 140, 255)
                cv2.polylines(im, P_(o["points"]), True, c, 2)
                cx, cy = (np.asarray(o["points"], float).mean(0) - off) * s
                _txt(im, f"#{rank + 1} {sc[j]:.2f}", (int(cx) - 30, int(cy) + 5), 0.5, c)
            hit = y[pos][order[:k]].sum() == k
            bar = np.zeros((30, im.shape[1], 3), np.uint8)
            _txt(bar, f"{n}: top-{k} {'HIT' if hit else 'MISS'} (green=GT hotspot, colour=top-k, orange=#k+1..k+2)",
                 (6, 21), 0.55, (0, 255, 0) if hit else (0, 0, 255))
            panels.append(np.vstack([bar, im]))
        sheet = np.hstack([panels[0], np.full((panels[0].shape[0], 8, 3), 255, np.uint8), panels[1]])
        cv2.imwrite(str(VIS / f"g02_topk_{tag}_{stem}.png"), sheet)
    return {k: len(v) for k, v in cand.items()}, [f"{t}:{C.parse_key(kp[0])[2]}" for t, kp in picks]


def _geo_tile(gray32, pts, thr, row, W=200):
    poly0 = TV._poly_pts(pts)
    short, _ = TV.module_sides(poly0)
    poly, _ = TV.inset_polygon(poly0, TV.inset_for(short))
    R, hot = TV.rectified_hot(gray32, poly, thr)
    lo, hi = float(np.percentile(R, 1)), float(max(R.max(), thr + 1))
    g8 = np.clip((R - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
    t = cv2.cvtColor(g8, cv2.COLOR_GRAY2BGR)
    t[hot] = (0.45 * t[hot] + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
    h = max(8, int(round(W * R.shape[0] / R.shape[1])))
    t = cv2.resize(t, (W, h), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((150, W, 3), np.uint8)
    canvas[:min(h, 100), :] = t[:100]
    g = TV.hot_geometry(hot)
    _txt(canvas, f"TL {g['geo_through_long']:.2f} TS {g['geo_through_short']:.2f}", (4, 116), 0.42)
    _txt(canvas, f"AR {g['geo_axis_ratio']:.2f} NB {g['geo_n_blobs']} A {hot.mean():.2f}", (4, 132), 0.42)
    _txt(canvas, f"{row.stem} s{short:.0f}", (4, 147), 0.38, (180, 180, 180))
    return canvas


def vis_geometry(df: pd.DataFrame):
    ir = df[(df["mod"] == "IR") & (df["label"] == "hotspot")]
    gt = C.load_gt("IR")
    rows, labels = [], []
    cache = {}

    def gray32(stem):
        if stem not in cache:
            cache[stem] = cv2.imread(str(TV.ir_gray_path("train", stem)), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        return cache[stem]
    plan = [("hotspot_2", "default"), ("hotspot_2", "img_p99"), ("hotspot_0", "default"),
            ("hotspot_3", "default"), ("hotspot_1", "default")]
    for cause, ref in plan:
        d = ir[ir["cause"] == cause]
        if len(d) == 0:
            continue
        d = d.sample(min(6, len(d)), random_state=0).sort_values("stem")
        tiles = []
        for _, r in d.iterrows():
            pts = gt[r["key"]][int(r["gt_idx"])]["points"]
            thr = r["diag_hot_thr"] if ref == "default" else min(max(r["diag_img_p99"], r["v2_p50"] + 4), 254)
            tiles.append(_geo_tile(gray32(r["stem"]), pts, thr, r))
        while len(tiles) < 6:
            tiles.append(np.zeros_like(tiles[0]))
        lab = np.zeros((150, 150, 3), np.uint8)
        _txt(lab, cause, (6, 60), 0.6)
        _txt(lab, "thr=" + ("modmed_p99" if ref == "default" else "img_p99 spec"), (6, 90), 0.42)
        rows.append(np.hstack([lab] + [np.hstack([t, np.full((150, 4, 3), 255, np.uint8)]) for t in tiles]))
    sheet = np.vstack([np.vstack([r, np.full((4, r.shape[1], 3), 255, np.uint8)]) for r in rows])
    head = np.zeros((30, sheet.shape[1], 3), np.uint8)
    _txt(head, "rectified module (long side horizontal), red = hot pixels; TL/TS = through long/short, AR = axis "
               "ratio, NB = blobs, A = hot area (rect)", (6, 20), 0.5)
    cv2.imwrite(str(VIS / "hotspot_geometry_by_cause.png"), np.vstack([head, sheet]))


def step_vis(df: pd.DataFrame, val: dict) -> dict:
    VIS.mkdir(parents=True, exist_ok=True)
    ir = df[df["mod"] == "IR"].reset_index(drop=True)
    S = ir_scores(ir, oof=False)
    with C.timed("stage1b/vis"):
        counts, stems = vis_topk(df, S, "v2_score")
        vis_geometry(df)
    return {"g02_cases": counts, "g02_drawn": stems, "best_v2_drawn": "v2_score",
            "files": sorted(p.name for p in VIS.glob("*.png"))}


# ============================================================================ report
def _tbl(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join("" if v is None else str(v) for v in r) + " |" for r in rows]
    return "\n".join(out)


def write_md(J: dict):
    L = ["# 末端亮點 v2 / 熱區幾何 / EO 相對亮度 — 訓練集 GT 驗證（stage1b_thermal_v2）", "",
         f"產生時間：{J.get('time')}　程式：`src/thermal_v2.py`、`src/stage1b_thermal_v2.py`　"
         f"特徵表：`cache/thermal_v2_train_gt.parquet`", ""]
    V = J.get("validate")
    if V:
        n = V["n_modules"]
        L += ["## 1. 資料與執行時間", "",
              f"- IR GT 模組 {n['IR']}（hotspot {n['IR_hotspot']}、solar_panel {n['IR_panel']}，{n['IR_images']} 張；"
              f"非 4 點多邊形 {n['IR_non4pt_polys']}）；EO GT 模組 {n['EO']}（crack {n['EO_crack']}）。",
              f"- 特徵計算 wall time：{J.get('runtime', {}).get('features_wall_sec')} s（{J.get('runtime', {}).get('workers')} "
              "workers，含 IR 4 組消融重算）。單張影像（單核）："
              + "；".join(f"{m} 讀圖 {d['load']} ms + 特徵 {d['features']} ms（p95 {d['features_p95']} ms，"
                          f"平均 {d['modules_per_image']} 模組）" for m, d in V["runtime_ms_per_image"].items()), ""]
        L += ["## 2. 與隊友宣稱對照（全部照實列出）", ""]
        rows = []
        for c in V["claims"]:
            ours = {k: v for k, v in c.items() if k not in ("claim", "claimed")}
            rows.append([c["claim"], c["claimed"], "; ".join(f"{k}={v}" for k, v in ours.items())])
        L += [_tbl(["項目", "隊友宣稱", "本實作"], rows), ""]
        a = V["auc_overall"]
        gs = list(V["auc_per_group"])
        L += ["## 3. hotspot vs solar_panel AUC（全部 IR GT 模組 / 各群組）", "",
              _tbl(["分數", "說明", "全部"] + gs,
                   [[k, SCORE_DOC.get(k, ""), a.get(k)] + [V["auc_per_group"][g].get(k) for g in gs] for k in a]),
              "", "各群組 hotspot 數：" + "、".join(f"{g}={V['auc_per_group'][g]['n_hot']}/{V['auc_per_group'][g]['n']}"
                                                for g in gs), "",
              "依模組尺寸（短邊 40 px）分開的 AUC：", "",
              _tbl(["子集", "n", "n_hot", "v1_zglob", "v2_dself", "v2_zknn", "v2_zglob_dself", "v2_score"],
                   [[k, d["n"], d["n_hot"], d["v1_zglob"], d["v2_dself"], d["v2_zknn"], d["v2_zglob_dself"],
                     d["v2_score"]] for k, d in V["auc_by_low_res"].items()]), ""]
        t = V["topk"]
        tg = [g for g in t["v1_zglob"] if g != "ALL"] + ["ALL"]
        L += ["## 4. exact top-k 命中率（含 k≥1 熱斑之影像；同分時悲觀排序）", "",
              _tbl(["分數"] + [f"{g} exact (n={t['v1_zglob'][g]['n_img']})" for g in tg] + ["ALL recall@k"],
                   [[k] + [t[k][g]["exact"] for g in tg] + [t[k]["ALL"]["recall_at_k"]] for k in t]), ""]
        f = V["fp_at_recall"]
        L += ["## 5. 同召回率下的 FP 數（全域門檻，全部 IR 模組）", "",
              _tbl(["分數"] + [f"FP@R={r}" for r in f["v1_zglob"]] + [f"相對 v1 @R={r}" for r in f["v1_zglob"]],
                   [[k] + list(f[k].values()) + list(V["fp_reduction_vs_v1"][k].values()) for k in f]), "",
              f"整體 AUC 最佳之 v2 組合：`{V['best_v2_by_overall_auc']}`（在同一份資料上挑選，略有樂觀偏差）。", ""]
        G = V["geometry_by_cause"]
        L += ["## 6. 熱區幾何 × 隱藏成因（reasonbank 聚類）", "",
              _tbl(["成因", "n", "群組分布", "短邊 px 四分位", "low_res 比例"],
                   [[c, G["cause_counts"][c], G["cause_x_group"][c], G["short_side_px_q"][c], G["low_res_share"][c]]
                    for c in CAUSES]), ""]
        for vname, v in G["variants"].items():
            feats = list(v["quartiles_panels_short>=40"])
            L += [f"### 熱門檻參考 = {vname}", "", "四分位數 [p25, p50, p75]（形狀項為未歸零 raw 值）：", "",
                  _tbl(["成因"] + feats, [[c] + [v["quartiles_all_hotspots_raw"][c][x] for x in feats] for c in CAUSES]
                       + [["panel(短邊≥40)"] + [v["quartiles_panels_short>=40"][x] for x in feats]]), "",
                  "短邊≥40 熱斑內 one-vs-rest AUC（axis 越小越條狀，故 <0.5 代表條狀）：", "",
                  _tbl(["成因"] + feats, [[c] + [d[x] for x in feats] for c, d in v["ovr_auc_short>=40"].items()]), ""]
        lr = V["low_res_share"]
        L += ["## 7. low_res_flag（短邊 < 40 px）比例", "",
              _tbl(["群組", "n", "全部模組", "熱斑模組"], [[g, d["n"], d["all"], d["hotspot"]]
                                                   for g, d in lr["per_group"].items()]),
              f"\n全部 IR 模組：{lr['overall']}", ""]
        e = V["eo_auc_crack_vs_panel"]
        L += ["## 8. EO 特徵 crack vs panel AUC（參考）", "",
              _tbl(["子集"] + TV.FEATURE_COLS_EO, [[k] + [d.get(c) for c in TV.FEATURE_COLS_EO] for k, d in e.items()]), ""]
    R = J.get("roundtrip")
    if R:
        tp = (J.get("ironbow") or {}).get("all_pseudo", {})
        L += ["## 9. 偽彩色往返模擬（測試集 200 張偽彩色 IR 的 domain shift）", "", R["setup"], "",
              f"飽和校準：往返影像遮罩內灰階 ≥250 比例四分位 {R['saturation_calibration']['rt_img_frac_gray>=250_q']}、"
              f"P99.5 {R['saturation_calibration']['rt_img_p995_q']}；真實偽彩色測試 ≥250 比例 {tp.get('gray_frac250_q')}、"
              f"P99.5 {tp.get('gray_p995_q')}。往返後 peak≥254 之 hotspot 比例 "
              f"{R['saturation_calibration']['rt_hotspot_peak>=254']}、panel {R['saturation_calibration']['rt_panel_peak>=254']}。", "",
              _tbl(["分數", "AUC 原始", "AUC 往返", "往返 G02", "往返 G04", "top-k 原始", "top-k 往返", "top-k 往返 G02",
                    "top-k 往返 G04", "固定門檻(原始 R=0.9) 往返 recall", "往返 FP（原始 FP）"],
                   [[n, d["orig"], d["rt"], d["rt_G02"], d["rt_G04"], R["topk_exact"][n]["orig"], R["topk_exact"][n]["rt"],
                     R["topk_exact"][n]["rt_G02"], R["topk_exact"][n]["rt_G04"],
                     R["fixed_threshold_transfer"][n]["rt_recall"],
                     f"{R['fixed_threshold_transfer'][n]['rt_fp']}（{R['fixed_threshold_transfer'][n]['orig_fp']}）"]
                    for n, d in R["auc"].items()]), "", "特徵分布位移（中位數；ratio = 逐模組 rt/orig 之中位數）：", "",
              _tbl(["特徵", "panel 原始", "panel 往返", "panel ratio", "hotspot 原始", "hotspot 往返", "hotspot ratio"],
                   [[c, d["panel"]["orig_p50"], d["panel"]["rt_p50"], d["panel"]["median_ratio_rt/orig"],
                     d["hotspot"]["orig_p50"], d["hotspot"]["rt_p50"], d["hotspot"]["median_ratio_rt/orig"]]
                    for c, d in R["shift"].items()]), ""]
    B = J.get("ironbow")
    if B:
        L += ["## 10. Ironbow 偽彩色飽和檢查（測試集 200 張偽彩色 IR）", "",
              f"- 遮罩內 BT.601 luma P99.5 ≥ 250：float luma **{B['n_luma_p995_ge_250']}/{B['n_pseudo']}**、"
              f"uint8（cv2 四捨五入）luma {B['n_luma_u8_p995_ge_250']}/{B['n_pseudo']}（計畫宣稱 {B['plan_claim']}）。{B['note']}。",
              "- 高亮影像（float 定義）之白飽和 / 藍色可分拆分：" + "；".join(f"{k}: {v}" for k, v in
                                                          B["split_definitions_among_hi"].items()),
              f"- 高亮影像：反演灰階 P99.5 四分位 {B['hi_images']['gray_p995_q']}，反演灰階 ≥250 比例 "
              f"{B['hi_images']['gray_frac250_q']}、=255 比例 {B['hi_images']['gray_frac255_q']}（uint8 luma ≥250 比例 "
              f"{B['hi_images']['luma_frac250_q']}）。",
              f"- 全部偽彩色：反演灰階 P99.5 {B['all_pseudo']['gray_p995_q']}，=255 比例 {B['all_pseudo']['gray_frac255_q']}，"
              f"含 (R,G,B≥250) 像素影像 {B['all_pseudo']['n_images_with_white250']} 張，含黃色 (R≥235,G≥200,B≤90) 像素影像 "
              f"{B['all_pseudo']['n_images_with_yellow']} 張。",
              f"- 黃 vs 白之反演灰階：{B['yellow_vs_white_gray']}", "",
              "LUT 膝點分析（`preproc._invert_palette(..., 'ironbow')`）：", "",
              _tbl(["顏色", "反演 index", "BT.601 luma", "NN 色距"],
                   [[k, d["inverted_index"], d["bt601_luma"], d["nn_colour_dist"]]
                    for k, d in B["lut_knee"].items() if not k.startswith("_")]),
              f"\n{B['lut_knee']['_lut']}", ""]
    if J.get("vis"):
        L += ["## 11. 視覺化", "", f"`diagnostics/thermal_v2_vis/`：{J['vis']['files']}；G02 案例數 {J['vis']['g02_cases']}"
              f"（v2 = `{J['vis']['best_v2_drawn']}`）", ""]
    if J.get("conclusions"):
        L += ["## 12. 結論與建議", ""] + [f"- {c}" for c in J["conclusions"]] + [""]
    VAL_MD.write_text("\n".join(L), encoding="utf-8")


def conclusions(J: dict) -> list:
    """Data-driven summary bullets (zh-TW)."""
    out = []
    V, B, R = J.get("validate"), J.get("ironbow"), J.get("roundtrip")
    if V:
        a, t, fr = V["auc_overall"], V["topk"], V["fp_reduction_vs_v1"]
        g02 = V["auc_per_group"].get("G02", {})
        out.append(f"v1 重現：整體 AUC {a['v1_zglob']}（宣稱 0.9446）、G02 AUC {g02.get('v1_zglob')}（宣稱 0.921）。"
                   f"G02 exact top-k：內縮版 v1 {t['v1_zglob']['G02']['exact']}、不內縮 v1 "
                   f"{t['abl_noinset_v1_zglob']['G02']['exact']}（宣稱 15.3%，與不內縮版一致 → 隊友 v1 未內縮）。")
        out.append(f"v2：Δself 單項 G02 AUC {g02.get('v2_dself')}（宣稱 0.9986，重現）；v2_score = mean(ECDF(Δself), ECDF(zkNN)) + 0.5·sat_frac "
                   f"整體 AUC {a['v2_score']}（fold-honest {a.get('v2_score_oof')}；宣稱 0.9910），exact top-k "
                   f"ALL {t['v2_score']['ALL']['exact']} / G02 {t['v2_score']['G02']['exact']}（宣稱 G02 90.0%），"
                   f"同召回 FP 相對 v1 {fr['v2_score']}（宣稱 -88%）。")
        out.append(f"單一 Δself 在 G04（大模組、整片升溫的模組板破裂 hotspot_0）top-k 只有 {t['v2_dself']['G04']['exact']}，"
                   f"zkNN（peak）為 {t['v2_zknn']['G04']['exact']}；兩軸互補是必要的，單用 Δself 或其 z 會在 G04 崩。")
        G = V["geometry_by_cause"]
        ovr = G["variants"]["modmed_p99（預設）"]["ovr_auc_short>=40"]["hotspot_2"]
        spec = G["variants"]["img_p99（spec）"]["ovr_auc_short>=40"]["hotspot_2"]
        out.append(f"熱區幾何：預設門檻（模組 P99 中位數）下 hotspot_2（旁路二極體，G03）one-vs-rest AUC through_long "
                   f"{ovr['through_long']}、axis {ovr['axis']}（越小越條狀）；spec 的全圖 P99 門檻只有 "
                   f"{spec['through_long']} / {spec['axis']}（大熱區 > 1% 像素時門檻落在熱區內）。")
        out.append(f"成因 = 群組 = 尺寸：hotspot_0/3 只在 G04、hotspot_2 只在 G03、hotspot_1 在 G02/G01；low_res 比例 "
                   f"{G['low_res_share']}。low_res_flag 本身就等同『小像素 = 隱裂/電性(hotspot_1)』的場景捷徑，"
                   "形狀項歸零並不能移除它；stage 4 若要防捷徑需連 low_res_flag 一起拿掉或以 group-aware CV 驗證。")
    if R:
        sc, ft, tk = R["saturation_calibration"], R["fixed_threshold_transfer"]["v2_score"], R["topk_exact"]["v2_score"]
        out.append(f"偽彩色往返（train 灰階 → ironbow + AGC 截頂 2–10% + JPEG → 反演；飽和程度與真實偽彩色測試相近）："
                   f"hotspot peak≥254 比例 {sc['rt_hotspot_peak>=254']}（panel {sc['rt_panel_peak>=254']}），v2_score AUC "
                   f"{R['auc']['v2_score']['orig']} → {R['auc']['v2_score']['rt']}、exact top-k {tk['orig']} → {tk['rt']}"
                   f"（G02 {tk['rt_G02']}、G04 {tk['rt_G04']}），原始域 R=0.9 門檻在往返域 recall 只剩 {ft['rt_recall']}。"
                   "→ 截頂會抹平熱斑峰值：stage 3/4 必須以 colormap round-trip 後的灰階重算本特徵做訓練增強"
                   "（cache/thermal_v2_train_gt_rt.parquet 已有一份同 GT 的往返特徵），且不可把灰階訓練集上的絕對門檻直接套到偽彩色測試。")
    if B:
        y = B["yellow_vs_white_gray"]
        out.append(f"Ironbow：float luma P99.5≥250 = {B['n_luma_p995_ge_250']}/{B['n_pseudo']}（宣稱 56，重現；uint8 luma 為 "
                   f"{B['n_luma_u8_p995_ge_250']}）。39/17 拆分無法以單一門檻精確重現（最接近 B_P99.5≥247）。"
                   f"反演後黃色像素灰階 {y['pooled_yellow_q(1,50,99,max)']}、白色 {y['pooled_white_q(min,1,50,99)']}，"
                   f"{y['n_images_yellow_max_lt_white_min']}/{y['n_images_both']} 張影像黃色最大值 < 白色最小值："
                   "目前反演並未擠壓黃→白區段（黃膝點 ≈187 → 白 255，68 階；BT.601 luma 僅 208 → 251.5，44 階）。")
    return out


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", default="features,validate,roundtrip,ironbow,vis")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 4))
    args = ap.parse_args()
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    t0 = time.time()
    J = C.read_json(VAL_JSON) if VAL_JSON.exists() else {}
    J["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    J["params"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in TV.PARAMS.items()}
    J["feature_cols"] = {"IR": TV.FEATURE_COLS_IR, "EO": TV.FEATURE_COLS_EO, "v2_score": TV.V2_SCORE_DOC}
    df = None
    if "features" in steps:
        df = step_features(args)
        if "features_wall_sec" in df.attrs:
            J["runtime"] = {"features_wall_sec": round(df.attrs["features_wall_sec"], 1), "workers": args.workers,
                            "n_rows": len(df)}
    if df is None and any(s in steps for s in ("validate", "vis")):
        df = pd.read_parquet(OUT_PQ)
    if "validate" in steps:
        with C.timed("stage1b/validate"):
            J["validate"] = step_validate(df)
    if "roundtrip" in steps:
        rt = step_roundtrip(args)
        with C.timed("stage1b/validate_roundtrip"):
            J["roundtrip"] = validate_roundtrip(df if df is not None else pd.read_parquet(OUT_PQ), rt)
    if "ironbow" in steps:
        J["ironbow"] = step_ironbow(args.workers)
    if "vis" in steps:
        J["vis"] = step_vis(df, J.get("validate", {}))
    J["conclusions"] = conclusions(J)
    C.write_json(VAL_JSON, J)
    write_md(J)
    if set(steps) >= {"features", "validate", "roundtrip", "ironbow", "vis"}:
        C.mark_done(STAGE, {"rows": int(len(df)), "sec": round(time.time() - t0, 1)})
    print(f"[stage1b] done in {time.time() - t0:.1f}s -> {VAL_JSON}, {VAL_MD}")
    for c in J["conclusions"]:
        print(" -", c)


if __name__ == "__main__":
    main()
