# -*- coding: utf-8 -*-
"""Stage 4 / step 1 (PLAN.md strategy 5.3): per-anomaly-instance feature table for the cause classifier and the
structured text of the VLM prompt.

    python src/stage4_features.py [--force] [--kinds oof,test] [--v2-source auto|crop|compute] [--v2-check N]

Rows (ids as SCHEMAS.md):
    OOF  source='gt'   every train crack (EO) / hotspot (IR) GT object (cause = recovered cluster id)
    OOF  source='cand' every OOF candidate with stage-3 p_anom >= stage4.vlm.min_p_anom
                       (cause = GT cause if it matches an anomaly GT with IoU >= clf.cand_min_iou, else null)
    test source='cand' every test candidate with p_anom >= min_p_anom
Feature groups (column prefixes; identical definitions for GT, OOF-candidate and test rows):
    s3_<cid>          stage-3 cause_probs of the instance (OOF w.r.t. the image fold)
    p_anom*           stage-3 anomaly probabilities;  emb_*, ctx_*  stage-3 embedding PCA / context features
    v2_*, geo_*, low_res_flag  (IR)  thermal_v2.FEATURE_COLS_IR of the instance: 末端亮點 v2 (Δ_self, k-NN / global
                      MAD-floored z, saturation ratio) + scale-free hot-region geometry (hot area fraction, axis
                      ratio, through-ratio along the long / short side, #blobs; shape terms 0 when low_res_flag=1),
                      plus v2_score (thermal_v2.v2_score: train-ECDF rank mean of Δ_self and z_kNN + 0.5 sat)
    eo_*  (EO)        thermal_v2.FEATURE_COLS_EO: brightness / contrast relative to the image's modules, highlight ratio
    g_*               quad geometry: log area / sides, aspect, rel_area (vs median module of the image), long-side
                      angle, centre position, border distance, in-quad foreground fraction
    i_*               image context from stage-2/3 candidates: #modules (= |B|, the stage-3 module set below), soft
                      #modules, #anomaly candidates (p>0.5, de-duplicated) in the image and excluding the instance
                      itself, max p_anom of the others
    pair_*, pc_<cid>  PAIRED modality (same stem, other mod) from its stage-2/3 candidates - never GT (train rows use
                      OOF predictions only), so train and test rows share one distribution: max p_anom, #p>0.5
                      (de-duplicated), soft count, #modules (|B|), module ratio, p_anom-weighted cause mix of its
                      anomaly candidates, and the paired v2 status over its module set B:
                        EO rows (paired IR): pair_v2_zknn_max, pair_v2_zglob_max, pair_v2_score_max, pair_v2_sat_max
                        IR rows (paired EO): pair_eo_absz_max (max |eo_rel_L_z|), pair_eo_highlight_max
    t_*  (IR)         strip-vs-spot descriptor of the rise channel (cache/ir_thermal_norm ch1) inside the quad:
                      module warmth, hot-pixel fraction, largest hot blob extent along the module long / short axis,
                      elongation + principal-axis alignment, #hot blobs, #hot cells on a 6x10 cell grid, longest
                      hot-cell runs, bypass-substring band contrast (3 bands along the short axis)
    e_*  (EO)         crack texture inside the quad (glare-normalised luminance): dark / bright pixel fractions,
                      edge density, gradient energy, largest dark blob extents, brightness relative to the image
    grp_low_res       report-only group (NOT a model input): IR low_res_flag, EO module short side < 40 px
    x_ir_pseudo       NOT a model input: 1 if the stem's IR image is pseudo-colour (stage-1 palette detection; only
                      test images) - shown to the VLM, which also sees round-tripped training frames flagged this way

thermal_v2 columns - source (features.v2_source):
    crop     read from crop_cls_probs (SCHEMAS.md contract extension: stage 3 writes FEATURE_COLS_IR + FEATURE_COLS_EO,
             0.0 for the other modality -> set to NaN here so the per-modality models ignore them)
    compute  recomputed here with stage 3's own module-set code (src/stage3_v2.py, config stage3.v2; SCHEMAS.md):
               B = the image's Stage-2 candidates with f_vote_fold >= 0.25, f_fold_frac >= 0.5 (fold-comparable vote,
               see stage3_v2) and mask_frac >= 0.5 (none -> all), greedy NMS at IoU > 0.3 in (f_vote, max conf)
               order; a train image without candidates falls back to its GT quads.
               Each row is evaluated in B with its own quad swapped in: 'base' (it is a member), 'replace' (it
               overlaps a member with IoU > 0.3 -> that member is replaced: GT rows, suppressed duplicates), 'add'.
               So GT rows see exactly the neighbours a perfectly localised candidate of the same module sees.
    auto     crop if every FEATURE_COLS column is present (non-null) in crop_cls_probs, else compute.
    The crop path also recomputes features.v2_check_images images with the compute rule and reports the differences
    (diagnostics/stage4_report.json['features'][kind]['v2_check']) - a cross-stage consistency check.
    tv_mode (str, not a model input) = the stage-3 module-set mode of the row.
Round-trip twins (OOF only): oof/stage4_features_rt.parquet = every IR GT anomaly row recomputed on the deterministic
    test-like ironbow round trip of its image (preproc.colormap_roundtrip, palettes=ironbow, p_clip=1 - the stage1b
    setting matched to the real pseudo-colour test IR): v2 (same B, same rule) + v2_score + t_* on the round-tripped
    rise channel; stage4_clf trains on them as twins (200/696 test IR are pseudo-colour: Δ_self x1.56, saturation up).

Outputs: oof/stage4_features.parquet, test_preds/stage4_features.parquet (+ 'poly', 'cause', 'gt_iou', 'fold').
The descriptor / v2 functions are re-used by stage4_vlm.py on jittered quads (train-time noise injection) and by
stage4_smoke_fake.py (fake crop_cls_probs carry the real v2 columns).
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import reasonbank as rb  # noqa: E402
import stage4_common as S  # noqa: E402
import thermal_v2 as TV  # noqa: E402

T_KEYS = ["t_valid", "t_base", "t_std", "t_p95", "t_max", "t_hot_frac", "t_n_blobs", "t_blob_frac", "t_ext_long",
          "t_ext_short", "t_elong", "t_pca_ratio", "t_axis_cos", "t_blob_cx", "t_blob_cy", "t_hot_cells",
          "t_hot_cells_frac", "t_run_long", "t_run_short", "t_band_max", "t_band_contrast", "t_band_hot"]
E_KEYS = ["e_valid", "e_lum", "e_lum_mad", "e_rel_lum", "e_dark_frac", "e_bright_frac", "e_edge", "e_grad",
          "e_n_dark_blobs", "e_blob_frac", "e_ext_long", "e_ext_short", "e_elong"]
V2_IR = list(TV.FEATURE_COLS_IR)
V2_EO = list(TV.FEATURE_COLS_EO)
V2_ALL = V2_IR + V2_EO
V2_MOD = {"IR": V2_IR, "EO": V2_EO}
PAIR_V2 = {"EO": ["pair_v2_zknn_max", "pair_v2_zglob_max", "pair_v2_score_max", "pair_v2_sat_max"],   # paired IR
           "IR": ["pair_eo_absz_max", "pair_eo_highlight_max"]}                                     # paired EO


# ============================================================================= geometry
def gt_quad(points) -> np.ndarray:
    """GT polygon -> ordered quad (2-point rectangles expanded like the grader's box())."""
    p = np.asarray(points, dtype=np.float64)
    if len(p) == 2:
        (x0, y0), (x1, y1) = p
        p = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    return C.quad_from_points(p)


def quad_geom(q, wh) -> dict:
    """Geometry of an ordered quad in an image of size wh=(W, H)."""
    q = C.order_quad(q)
    W, H = wh
    e = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    a, b = (e[0] + e[2]) / 2.0, (e[1] + e[3]) / 2.0
    long_, short = max(a, b), max(1e-6, min(a, b))
    v = (q[1] - q[0]) if a >= b else (q[2] - q[1])
    ang = math.degrees(math.atan2(abs(v[1]), abs(v[0])))        # 0 = long side horizontal, 90 = vertical
    area = C.poly_area(q)
    c = q.mean(axis=0)
    border = min(q[:, 0].min(), q[:, 1].min(), W - q[:, 0].max(), H - q[:, 1].max()) / min(W, H)
    return {"g_log_area": math.log(max(area, 1.0)), "g_log_long": math.log(max(long_, 1.0)),
            "g_log_short": math.log(max(short, 1.0)), "g_aspect": long_ / short, "g_angle": ang,
            "g_cx": float(c[0] / W), "g_cy": float(c[1] / H), "g_border": float(border), "_area": area}


def _blob_shape(mask: np.ndarray, Wc: int, Hc: int, min_px: int):
    """Largest 8-connected component of a bool mask in a rectified (long=x) module frame."""
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return 0, None
    areas = st[1:, cv2.CC_STAT_AREA]
    n_big = int((areas >= min_px).sum())
    j = 1 + int(np.argmax(areas))
    ys, xs = np.nonzero(lab == j)
    ext_l = (xs.max() - xs.min() + 1) / Wc
    ext_s = (ys.max() - ys.min() + 1) / Hc
    pts = np.stack([xs / Wc, ys / Hc], 1)
    if len(pts) >= 3:
        ev, evec = np.linalg.eigh(np.cov(pts.T) + 1e-9 * np.eye(2))
        ratio = float(math.sqrt(max(ev[1], 1e-12) / max(ev[0], 1e-12)))
        cos = float(abs(evec[0, 1]))                         # principal axis vs module long axis (x)
    else:
        ratio, cos = 1.0, 1.0
    return n_big, {"frac": float(areas.max()), "ext_l": float(ext_l), "ext_s": float(ext_s),
                   "elong": float(ext_l / max(ext_s, 1.0 / Hc)), "ratio": ratio, "cos": cos,
                   "cx": float(cen[j][0] / Wc), "cy": float(cen[j][1] / Hc)}


def _runs(b: np.ndarray) -> int:
    best = cur = 0
    for x in b:
        cur = cur + 1 if x else 0
        best = max(best, cur)
    return best


def thermal_descriptor(rise_u8: np.ndarray, mask: np.ndarray, quad, p: dict | None = None) -> dict:
    """Strip-vs-spot descriptor of an IR module (see module docstring). rise_u8 = ir_thermal_norm channel 1
    (128 + rise_scale * (I - median) / IQR); values are converted back to IQR units of the image."""
    p = p or S.s4()["features"]
    out = {k: np.nan for k in T_KEYS}
    Wc, Hc = p["ir_rect_wh"]
    rs = float((C.cfg().get("stage1") or {}).get("ir_thermal", {}).get("rise_scale", 24.0))
    r = C.rectify(rise_u8.astype(np.float32), quad, (Wc, Hc))
    m = C.rectify(mask.astype(np.uint8) * 255, quad, (Wc, Hc)) > 127
    out["t_valid"] = float(m.mean())
    if m.sum() < 0.1 * Wc * Hc:
        return out
    v = (r - 128.0) / rs
    vals = v[m]
    base = float(np.median(vals))
    mad = 1.4826 * float(np.median(np.abs(vals - base)))
    thr = base + max(p["hot_k"] * mad, p["hot_min"])
    hot = m & (v > thr)
    out.update(t_base=base, t_std=float(vals.std()), t_p95=float(np.percentile(vals, 95) - base),
               t_max=float(vals.max() - base), t_hot_frac=float(hot.sum() / m.sum()))
    n_big, blob = _blob_shape(hot, Wc, Hc, max(4, int(0.005 * m.sum())))
    out["t_n_blobs"] = float(n_big)
    if blob is None:
        out.update(t_blob_frac=0.0, t_ext_long=0.0, t_ext_short=0.0, t_elong=0.0, t_pca_ratio=0.0,
                   t_axis_cos=0.0, t_blob_cx=0.5, t_blob_cy=0.5)
    else:
        out.update(t_blob_frac=blob["frac"] / m.sum(), t_ext_long=blob["ext_l"], t_ext_short=blob["ext_s"],
                   t_elong=blob["elong"], t_pca_ratio=blob["ratio"], t_axis_cos=blob["cos"],
                   t_blob_cx=blob["cx"], t_blob_cy=blob["cy"])
    gs, gl = p["cell_grid"]
    ys = np.linspace(0, Hc, gs + 1).astype(int)
    xs = np.linspace(0, Wc, gl + 1).astype(int)
    cell_hot = np.zeros((gs, gl), bool)
    for i in range(gs):
        for j in range(gl):
            mm = m[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            if mm.sum() > 0:
                cell_hot[i, j] = hot[ys[i]:ys[i + 1], xs[j]:xs[j + 1]][mm].mean() >= 0.3
    out.update(t_hot_cells=float(cell_hot.sum()), t_hot_cells_frac=float(cell_hot.mean()),
               t_run_long=max(_runs(row) for row in cell_hot) / gl,
               t_run_short=max(_runs(col) for col in cell_hot.T) / gs)
    bands = np.linspace(0, Hc, 4).astype(int)
    bm, bh = [], []
    for i in range(3):
        mm = m[bands[i]:bands[i + 1]]
        vv = v[bands[i]:bands[i + 1]][mm]
        bm.append(float(vv.mean() - base) if vv.size else 0.0)
        bh.append(float(hot[bands[i]:bands[i + 1]][mm].mean()) if vv.size else 0.0)
    out.update(t_band_max=max(bm), t_band_contrast=max(bm) - float(np.median(bm)), t_band_hot=max(bh))
    return out


def eo_descriptor(gray: np.ndarray, mask: np.ndarray, quad, img_stats: tuple, p: dict | None = None) -> dict:
    """Crack texture of an EO module on the glare-normalised luminance (uint8)."""
    p = p or S.s4()["features"]
    out = {k: np.nan for k in E_KEYS}
    Wc, Hc = p["eo_rect_wh"]
    g = C.rectify(gray, quad, (Wc, Hc)).astype(np.float32)
    m = C.rectify(mask.astype(np.uint8) * 255, quad, (Wc, Hc)) > 127
    out["e_valid"] = float(m.mean())
    if m.sum() < 0.1 * Wc * Hc:
        return out
    vals = g[m]
    base = float(np.median(vals))
    mad = 1.4826 * float(np.median(np.abs(vals - base)))
    d = max(p["dark_k"] * mad, p["dark_min"])
    dark = m & (g < base - d)
    img_med, img_iqr = img_stats
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    gm = np.sqrt(gx * gx + gy * gy)
    inner = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    # edge density from the Sobel magnitude (NOT cv2.Canny: OpenCV 5.0.0's serial Canny path corrupts the heap on
    # some real crops when cv2.setNumThreads(0/1) is used in worker processes - reproduced with MALLOC_CHECK_=3)
    edges = gm > float(p.get("edge_thr", 120.0))
    out.update(e_lum=base / 255.0, e_lum_mad=mad / 255.0, e_rel_lum=(base - img_med) / max(img_iqr, 1.0),
               e_dark_frac=float(dark.sum() / m.sum()), e_bright_frac=float((m & (g > base + d)).sum() / m.sum()),
               e_edge=float(edges[inner].mean()) if inner.any() else 0.0,
               e_grad=float(gm[inner].mean() / (mad + 1.0)) if inner.any() else 0.0)
    n_big, blob = _blob_shape(dark, Wc, Hc, max(6, int(0.002 * m.sum())))
    out["e_n_dark_blobs"] = float(n_big)
    if blob is None:
        out.update(e_blob_frac=0.0, e_ext_long=0.0, e_ext_short=0.0, e_elong=0.0)
    else:
        out.update(e_blob_frac=blob["frac"] / m.sum(), e_ext_long=blob["ext_l"], e_ext_short=blob["ext_s"],
                   e_elong=blob["elong"])
    return out


# ============================================================================= image-level descriptors (workers)
def load_desc_inputs(split: str, mod: str, stem: str):
    """(channel image, fg mask, image stats) used by the descriptors (also used by stage4_vlm)."""
    mask = C.load_mask(split, mod, stem)
    norm = C.load_norm(split, mod, stem)
    if mod == "IR":
        return norm[..., 1], mask, None
    gray = cv2.cvtColor(norm, cv2.COLOR_RGB2GRAY)
    v = gray[mask] if mask.any() else gray.ravel()
    q25, q50, q75 = np.percentile(v, [25, 50, 75])
    return gray, mask, (float(q50), float(q75 - q25))


def descriptor(mod: str, chan, mask, stats, quad, p=None) -> dict:
    return thermal_descriptor(chan, mask, quad, p) if mod == "IR" else eo_descriptor(chan, mask, quad, stats, p)


def _desc_job(task):
    split, mod, stem, items, p = task
    cv2.setNumThreads(1)
    chan, mask, stats = load_desc_inputs(split, mod, stem)
    fg = mask.astype(np.uint8)
    res = []
    for rid, quad in items:
        d = descriptor(mod, chan, mask, stats, quad, p)
        # in-quad foreground fraction (detector quads may spill onto the black background)
        poly = np.round(np.asarray(quad)).astype(np.int32)
        qm = np.zeros_like(fg)
        cv2.fillPoly(qm, [poly], 1)
        n = int(qm.sum())
        d["g_fg_frac"] = float((qm & fg).sum() / n) if n else 0.0
        res.append((rid, d))
    return res


# ============================================================================= module sets (de-duplication)
def _bboxes(quads) -> np.ndarray:
    if not len(quads):
        return np.zeros((0, 4))
    return np.array([[q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()] for q in quads], dtype=np.float64)


def is_dup(g, h, iou_thr: float, cover_thr: float) -> bool:
    """Duplicate rule of the module set (shapely geoms): IoU >= iou_thr or intersection / min(area) >= cover_thr
    (the second catches fragments / nested boxes whose IoU with the full module is small)."""
    if g.is_empty or h.is_empty:
        return False
    inter = g.intersection(h).area
    if inter <= 0:
        return False
    a, b = g.area, h.area
    return inter / (a + b - inter) >= iou_thr or inter / max(min(a, b), 1e-9) >= cover_thr


def greedy_set(quads: list, scores, eligible, iou_thr: float, cover_thr: float, geoms=None, bb=None) -> np.ndarray:
    """bool keep-mask: eligible quads visited by descending score (ties: input order); a quad is kept unless it
    duplicates (is_dup) an already kept one. Zero-area quads are never kept."""
    n = len(quads)
    keep = np.zeros(n, bool)
    if n == 0:
        return keep
    geoms = geoms if geoms is not None else [C.to_shapely(q) for q in quads]
    bb = _bboxes(quads) if bb is None else bb
    kept = np.zeros(n, np.int64)                        # indices of kept quads (first nk entries)
    nk = 0
    for i in np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable"):
        if not eligible[i] or geoms[i].is_empty or geoms[i].area <= 0:
            continue
        b, K = bb[i], bb[kept[:nk]]
        near = kept[:nk][~((K[:, 0] > b[2]) | (K[:, 2] < b[0]) | (K[:, 1] > b[3]) | (K[:, 3] < b[1]))]
        if not any(is_dup(geoms[i], geoms[j], iou_thr, cover_thr) for j in near):
            keep[i] = True
            kept[nk] = i
            nk += 1
    return keep


# ============================================================================= thermal_v2 features
@lru_cache(maxsize=1)
def v2_cfg() -> dict:
    """Stage-3 module-set definition (stage3_common.s3()['v2'] = stage3_v2.V2_DEFAULTS <- v1.yaml stage3.v2)."""
    import stage3_common as S3
    return dict(S3.s3()["v2"])


def add_v2_score(df: pd.DataFrame) -> pd.DataFrame:
    """v2_score (thermal_v2.v2_score, label-free train ECDF reference) for rows whose IR v2 columns are present."""
    df = df.copy()
    df["v2_score"] = np.nan
    if len(df) and all(c in df.columns for c in ("v2_dself", "v2_zknn", "v2_sat_frac")):
        m = df[["v2_dself", "v2_zknn", "v2_sat_frac"]].notna().all(axis=1).to_numpy()
        if m.any():
            df.loc[m, "v2_score"] = TV.v2_score(df.loc[m])
    return df


def _mask_other_mod(df: pd.DataFrame) -> pd.DataFrame:
    """Contract: crop_cls_probs carries the other modality's v2 columns as 0.0 -> NaN (models ignore them)."""
    df = df.copy()
    for c in V2_ALL:
        if c not in df.columns:
            df[c] = np.nan
    mods = df["mod"] if "mod" in df.columns else df["key"].map(lambda k: C.parse_key(k)[1])
    for mod, cols in V2_MOD.items():
        other = [c for c in V2_ALL if c not in cols]
        df.loc[(mods == mod).to_numpy(), other] = np.nan
    return df


def v2_source_of(crop: pd.DataFrame, want: str) -> str:
    """'crop' if stage 3 delivered the thermal_v2 columns (not all-NaN for the modalities present), else 'compute'."""
    has = all(c in crop.columns for c in V2_ALL) and all(
        crop.loc[crop["mod"] == m, V2_MOD[m]].notna().any().all() for m in C.MODS if (crop["mod"] == m).any())
    if want == "crop" and not has:
        raise RuntimeError("features.v2_source=crop but crop_cls_probs lacks the thermal_v2 FEATURE_COLS columns")
    if want == "compute":
        return "compute"
    return "crop" if has else "compute"


def v2_from_crop(crop: pd.DataFrame):
    """(candidate table [key, cand_id, V2_ALL, tv_mode], GT table [key, gt_idx, ...]) from crop_cls_probs."""
    extra = ["tv_mode"] if "tv_mode" in crop.columns else []
    c = _mask_other_mod(crop[crop["source"] == "cand"][["key", "mod", "cand_id"] + V2_ALL + extra])
    g = _mask_other_mod(crop[crop["source"] == "gt"][["key", "mod", "gt_idx"] + V2_ALL + extra])
    return c.drop(columns=["mod"]).reset_index(drop=True), g.drop(columns=["mod"]).reset_index(drop=True)


def _rt_gray(split: str, stem: str, gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Deterministic test-like pseudo-colour round trip of a train IR gray (ironbow, AGC clip, JPEG -> inversion),
    the setting stage1b validated against the real pseudo-colour test IR."""
    import preproc as P
    rng = np.random.default_rng(zlib.crc32(f"stage4_rt/{split}/{stem}".encode()))
    return P.colormap_roundtrip(gray, mask, rng, palettes=("ironbow",), p_clip=1.0)


def _v2_job(task):
    """Worker: thermal_v2 features of the targets of one image with the stage-3 module-set rule (stage3_v2):
    B = resolve_base(candidates | GT fallback), each target evaluated in B with itself swapped in.
    task = (split, mod, stem, cand_arrays | None, gt_quads | None, targets [(src, id, quad)], cfg, rt, fp);
    rt=True (IR): the image is the test-like round trip and the t_* descriptor is recomputed on its rise channel.
    -> (key, [(src, id, {V2_MOD[mod] cols, tv_mode[, t_*]})])"""
    import stage3_v2 as V2
    split, mod, stem, arr, gtq, targets, cfg, rt, fp = task
    cv2.setNumThreads(1)
    img, mask = TV.load_image(split, mod, stem)
    rise = None
    if rt and mod == "IR":
        import preproc as P
        img = _rt_gray(split, stem, img, mask)
        rise = P.ir_thermal3(img, mask)[..., 1]
    base_q, base_ids, kind, _ = V2.resolve_base(arr, gtq, cfg)
    pos = {int(c): i for i, c in enumerate(base_ids)}
    T = []
    for src, ident, q in targets:
        if kind == "cand":
            sp = pos.get(int(ident), -1) if src == "cand" else -1
        elif kind == "gt_fallback":
            sp = int(ident) if src == "gt" else -1
        else:
            sp = -1
        T.append({"quad": np.asarray(q, np.float64), "self_pos": sp})
    rows = V2.image_rows(mod, img, mask, base_q, T, cfg, base_kind=kind) if T else []
    out = []
    for (src, ident, q), r in zip(targets, rows):
        vals = {c: float(r[c]) for c in V2_MOD[mod]}
        vals["tv_mode"] = r["tv_mode"]
        if rise is not None:
            vals.update(thermal_descriptor(rise, mask, np.asarray(q, np.float64), fp))
        out.append((src, int(ident), vals))
    return C.key_of(split, mod, stem), out


def compute_v2(ctx: "ImageContext", keys, extra_ids: dict, gt_targets: dict, ex, all_cands: bool = False,
               rt: bool = False):
    """compute path with the stage-3 rule (module docstring). keys: images whose module-set members B get features
    (paired maxima); extra_ids: key -> cand_ids needing features outside B (all_cands=True: every candidate);
    gt_targets: key -> [(gt_idx, quad)] GT rows; rt=True: on the test-like round trip of the IR gray (twins).
    -> (candidate table [key, cand_id, V2_ALL, tv_mode], GT table [key, gt_idx, V2_ALL, tv_mode (+ t_* if rt)])"""
    cfg, fp = v2_cfg(), S.s4()["features"]
    keys = set(keys)
    tasks = []
    for key in sorted(keys | set(gt_targets)):
        split, mod, stem = C.parse_key(key)
        d = ctx.by_key.get(key) if ctx is not None else None
        targets = []
        if d is not None and key in keys:
            ids = d["cand_id"]
            want = set(int(c) for c in ids[d["in_set"]])
            want |= set(int(c) for c in ids) if all_cands else set(int(c) for c in extra_ids.get(key, ()))
            targets += [("cand", c, d["quads"][d["pos"][c]]) for c in sorted(want) if c in d["pos"]]
        targets += [("gt", int(gi), q) for gi, q in gt_targets.get(key, [])]
        if not targets:
            continue
        gtq = [C.quad_from_points(o["points"]) for o in C.load_gt(mod).get(key, [])] if split == "train" else None
        tasks.append((split, mod, stem, d["arr"] if d is not None else None, gtq or None, targets, cfg, rt, fp))
    tasks.sort(key=lambda t: -len(t[5]) * (1 + len((t[3] or {}).get("quads", []))))    # long images first
    rows = {"cand": [], "gt": []}
    for key, out in ex.map(_v2_job, tasks, chunksize=1):
        for src, ident, vals in out:
            rows[src].append({"key": key, ("cand_id" if src == "cand" else "gt_idx"): ident, **vals})
    def frame(recs, idc, extra):
        cols = ["key", idc] + V2_ALL + ["tv_mode"] + extra
        f = pd.DataFrame(recs).reindex(columns=cols)
        f[idc] = f[idc].astype(np.int64)                 # typed even when empty (merges on key / id)
        f["key"] = f["key"].astype(object)
        f[V2_ALL + extra] = f[V2_ALL + extra].astype(np.float64)
        return f
    return frame(rows["cand"], "cand_id", []), frame(rows["gt"], "gt_idx", T_KEYS if rt else [])


def gt_targets_of(df: pd.DataFrame, mod: str | None = None) -> dict:
    """key -> [(gt_idx, quad)] of the GT rows of a feature table (optionally one modality)."""
    g = df[(df["source"] == "gt") & ((df["mod"] == mod) if mod else True)]
    out: dict = {}
    for key, gi, p in zip(g["key"], g["gt_idx"], g["poly"]):
        out.setdefault(key, []).append((int(gi), C.poly_from_json(p)))
    return out


def gt_quads_of(key: str) -> list:
    """GT quads of a train image (stage-3 gt_fallback base set)."""
    return [C.quad_from_points(o["points"]) for o in C.load_gt(C.parse_key(key)[1]).get(key, [])]


def v2_instance(mod: str, img: np.ndarray, mask: np.ndarray, arr: dict | None, gtq: list | None, quad) -> dict:
    """thermal_v2 features of an arbitrary quad of one image with the stage-3 rule (B from the image's candidate
    arrays `arr`, GT fallback `gtq`; the quad replaces its max-IoU member or is added). Used by the VLM on jittered /
    round-tripped training instances. IR rows also get v2_score."""
    import stage3_v2 as V2
    cfg = v2_cfg()
    base_q, _, kind, _ = V2.resolve_base(arr, gtq, cfg)
    r = V2.image_rows(mod, img, mask, base_q, [{"quad": np.asarray(quad, np.float64), "self_pos": -1}], cfg,
                      base_kind=kind)[0]
    out = {c: float(r[c]) for c in V2_MOD[mod]}
    if mod == "IR":
        out["v2_score"] = float(TV.v2_score(pd.DataFrame([out]))[0])
    return out


def rt_twin_table(ctx: "ImageContext", df: pd.DataFrame, ex) -> pd.DataFrame:
    """IR GT anomaly rows recomputed on the test-like ironbow round trip of their image: v2 (stage-3 rule, same B) +
    v2_score + t_* (rise channel of the round-tripped gray). -> [key, gt_idx, V2_IR, v2_score, tv_mode, T_KEYS]"""
    tg = gt_targets_of(df, "IR")
    if not tg:
        return pd.DataFrame(columns=["key", "gt_idx"] + V2_IR + ["v2_score", "tv_mode"] + T_KEYS)
    _, g = compute_v2(ctx, set(), {}, tg, ex, rt=True)
    g = add_v2_score(g)
    return g[["key", "gt_idx"] + V2_IR + ["v2_score", "tv_mode"] + T_KEYS]


@lru_cache(maxsize=1)
def _rt_table() -> pd.DataFrame | None:
    return C.load_df(S.FEAT_RT) if S.FEAT_RT.exists() else None


def rt_twin_rows(gt_rows: pd.DataFrame) -> pd.DataFrame:
    """IR GT rows with their v2 columns, v2_score and t_* replaced by the round-trip values of the same object
    (oof/stage4_features_rt.parquet). Every other column is copied (stage-3 outputs / geometry / paired status are
    not available for the round-tripped image)."""
    rt = _rt_table()
    d = gt_rows[(gt_rows["mod"] == "IR") & (gt_rows["source"] == "gt")]
    if rt is None or d.empty:
        return d.iloc[0:0].copy()
    rep = V2_IR + ["v2_score"] + T_KEYS
    t = d[[c for c in d.columns if c not in rep]].merge(rt[["key", "gt_idx"] + rep], on=["key", "gt_idx"],
                                                         how="inner")
    return t[list(d.columns)]


# ============================================================================= per-image candidate context
class ImageContext:
    """Candidates of every image (both modalities) with module score, p_anom, stage-3 cause probs, the module set
    B (in_set; stage3_v2.base_set: f_vote / mask_frac eligibility + NMS - the thermal_v2 neighbour set of stage 3)
    and the de-duplicated anomaly set (an_set: p_anom > anom_thr, greedy by p_anom)."""

    def __init__(self, cand: pd.DataFrame, crop: pd.DataFrame):
        import stage3_v2 as V2
        p = S.s4()["features"]
        self.p = p
        cfg = v2_cfg()
        cc = crop[crop["source"] == "cand"][["key", "cand_id", "p_anom", "cause_probs"]]
        df = cand.merge(cc, on=["key", "cand_id"], how="left").sort_values(["key", "cand_id"], kind="stable")
        df["p_anom"] = df["p_anom"].fillna(0.0)
        df["module_score"] = S.module_score(df)
        self.by_key = {}
        iou, cov = float(p["anom_nms_iou"]), float(p["dedup_cover"])
        for key, g in df.groupby("key", sort=False):
            _, mod, _ = C.parse_key(key)
            cids = rb.clusters_for(C.ANOM[mod])
            arr = V2.cand_arrays(g)
            quads = [np.asarray(q, np.float64) for q in arr["quads"]]
            geoms = [C.to_shapely(q) for q in quads]
            bb = _bboxes(quads)
            areas = np.array([C.poly_area(q) for q in quads])
            ms = g["module_score"].to_numpy()
            pa = g["p_anom"].to_numpy()
            P = np.stack([S.pvec(s, cids) for s in g["cause_probs"]]) if len(g) else np.zeros((0, len(cids)))
            keep, _ = V2.base_set(arr["quads"], arr["f_vote"], arr["conf"], arr["mask_frac"], arr["cand_id"], cfg,
                                  arr.get("vote_fold"), arr.get("fold_frac"))
            in_set = np.zeros(len(g), bool)
            in_set[keep] = True
            an_set = greedy_set(quads, pa, pa > p["anom_thr"], iou, cov, geoms, bb)
            med = float(np.median(areas[in_set])) if in_set.any() else (float(np.median(areas)) if len(areas) else np.nan)
            ids = g["cand_id"].to_numpy()
            self.by_key[key] = {"cand_id": ids, "pos": {int(c): i for i, c in enumerate(ids)}, "quads": quads, "arr": arr,
                                "geoms": geoms, "bb": bb, "areas": areas, "ms": ms, "pa": pa, "P": P, "cids": cids,
                                "in_set": in_set, "an_set": an_set, "n_mod": int(in_set.sum()),
                                "n_mod_soft": float(ms.sum()), "med_area": med, "v2": None}

    def attach_v2(self, v2c: pd.DataFrame):
        """Per-candidate v2 values (aligned with cand_id order; NaN where absent) for the paired-status maxima."""
        cols = V2_ALL + ["v2_score"]
        idx = {k: g for k, g in v2c.groupby("key", sort=False)} if len(v2c) else {}
        for key, d in self.by_key.items():
            V = np.full((len(d["cand_id"]), len(cols)), np.nan)
            g = idx.get(key)
            if g is not None:
                pos = np.array([d["pos"].get(int(c), -1) for c in g["cand_id"]])
                ok = pos >= 0
                V[pos[ok]] = g[cols].to_numpy(np.float64)[ok]
            d["v2"] = pd.DataFrame(V, columns=cols)

    def _selfmask(self, d: dict, quad) -> np.ndarray:
        """bool: candidates that are NOT the instance itself (IoU < self_iou)."""
        others = np.ones(len(d["pa"]), bool)
        g = C.to_shapely(quad)
        x0, y0, x1, y1 = quad[:, 0].min(), quad[:, 1].min(), quad[:, 0].max(), quad[:, 1].max()
        for j, (h, b) in enumerate(zip(d["geoms"], d["bb"])):
            if b[2] < x0 or b[0] > x1 or b[3] < y0 or b[1] > y1:
                continue                                 # disjoint bounding boxes
            inter = g.intersection(h).area
            u = g.area + h.area - inter
            if u > 0 and inter / u >= self.p["self_iou"]:
                others[j] = False
        return others

    def image_feats(self, key: str, quad, area: float) -> dict:
        d = self.by_key.get(key)
        if d is None:
            return {"i_n_mod": 0.0, "i_n_mod_soft": 0.0, "i_n_anom": 0.0, "i_n_anom_others": 0.0,
                    "i_max_p_others": 0.0, "g_rel_area": np.nan}
        others = self._selfmask(d, quad)
        po = d["pa"][others]
        return {"i_n_mod": float(d["n_mod"]), "i_n_mod_soft": d["n_mod_soft"],
                "i_n_anom": float(d["an_set"].sum()), "i_n_anom_others": float((d["an_set"] & others).sum()),
                "i_max_p_others": float(po.max()) if po.size else 0.0,
                "g_rel_area": area / d["med_area"] if d["med_area"] and d["med_area"] > 0 else np.nan}

    def paired_feats(self, key: str, n_mod_self: float) -> dict:
        split, mod, stem = C.parse_key(key)
        pk = C.key_of(split, S.other(mod), stem)
        lab = C.ANOM[S.other(mod)]
        cids = rb.clusters_for(lab)
        out = {f"pc_{c}": 0.0 for c in cids}
        out.update({c: np.nan for c in PAIR_V2[mod]})
        d = self.by_key.get(pk)
        if d is None or len(d["pa"]) == 0:
            out.update(pair_max_p=0.0, pair_n_anom=0.0, pair_soft=0.0, pair_n_mod=0.0, pair_mod_ratio=0.0,
                       pair_present=0.0)
            return out
        pa = d["pa"]
        out.update(pair_max_p=float(pa.max()), pair_n_anom=float(d["an_set"].sum()), pair_soft=float(pa.sum()),
                   pair_n_mod=float(d["n_mod"]), pair_mod_ratio=float(d["n_mod"] / max(1.0, n_mod_self)),
                   pair_present=1.0)
        w = np.where(pa >= self.p["pair_cause_min_p"], pa, 0.0)
        if w.sum() > 0:
            mix = (d["P"] * w[:, None]).sum(0) / w.sum()
            out.update({f"pc_{c}": float(v) for c, v in zip(cids, mix)})
        if d["v2"] is not None and d["in_set"].any():
            V = d["v2"][d["in_set"]]

            def mx(s):
                s = s.dropna()
                return float(s.max()) if len(s) else np.nan
            if mod == "EO":                                  # paired IR: strongest 末端亮點 v2 over its module set
                out.update(pair_v2_zknn_max=mx(V["v2_zknn"]), pair_v2_zglob_max=mx(V["v2_zglob"]),
                           pair_v2_score_max=mx(V["v2_score"]), pair_v2_sat_max=mx(V["v2_sat_frac"]))
            else:                                            # paired EO: strongest relative brightness deviation
                out.update(pair_eo_absz_max=mx(V["eo_rel_L_z"].abs()), pair_eo_highlight_max=mx(V["eo_highlight_frac"]))
        return out

    def paired_anomaly_quads(self, key: str) -> list:
        """[(quad, p_anom)] of the de-duplicated anomaly candidates (p_anom > anom_thr) of an image (VLM drawing)."""
        d = self.by_key.get(key)
        if d is None:
            return []
        return [(d["quads"][i], float(d["pa"][i])) for i in np.flatnonzero(d["an_set"])]

    def module_quads(self, key: str) -> list:
        d = self.by_key.get(key)
        return [] if d is None else [d["quads"][i] for i in np.flatnonzero(d["in_set"])]


# ============================================================================= build
def _crop_feats(crop: pd.DataFrame) -> pd.DataFrame:
    """Stage-3 columns renamed into feature columns (+ s3_<cid> expanded from cause_probs). The thermal_v2 columns
    are handled separately (v2_from_crop)."""
    keep = ["key", "source", "cand_id", "gt_idx", "p_anom"] + [c for c in crop.columns if c.startswith(
        ("p_anom_", "emb_", "ctx_"))]
    out = crop[keep].copy()
    for lab in rb.ANOMALY_LABELS:
        for c in rb.clusters_for(lab):
            out[f"s3_{c}"] = np.nan
    for mod in C.MODS:
        sel = crop["mod"] == mod
        cids = rb.clusters_for(C.ANOM[mod])
        if sel.any():
            P = np.stack([S.pvec(s, cids) for s in crop.loc[sel, "cause_probs"]])
            for j, c in enumerate(cids):
                out.loc[sel, f"s3_{c}"] = P[:, j]
    return out


@lru_cache(maxsize=1)
def _palette_info() -> dict:
    """stage-1 IR palette detection (cache/ir_palette_info.json): key -> {"pseudo": bool, ...}."""
    p = C.CACHE / "ir_palette_info.json"
    return C.read_json(p) if p.exists() else {}


def _executor(workers: int) -> ProcessPoolExecutor:
    # spawn (not fork): the parent already initialised OpenCV's thread pool, forked children then crash
    return ProcessPoolExecutor(max_workers=int(workers), mp_context=mp.get_context("spawn"),
                               initializer=cv2.setNumThreads, initargs=(1,))


def _sample_keys(keys, n: int, salt: str) -> list:
    keys = sorted(keys)
    return sorted(keys, key=lambda k: zlib.crc32(f"{salt}/{k}".encode()))[:n] if len(keys) > n else keys


def v2_check(ctx: ImageContext, df: pd.DataFrame, crop_v2: dict, n_img: int, ex, kind: str) -> dict:
    """Crop path: recompute the v2 columns of the instance rows of n_img images with the stage-3 rule (stage3_v2) and
    compare with stage 3's delivered values crop_v2 = {'cand': table, 'gt': table}: median / p95 / max |diff| per
    column and the share of rows with |diff| > 1e-3 (should all be ~0: same library, same rule)."""
    keys = _sample_keys(set(df["key"]), n_img, f"v2check/{kind}")
    sub = df[df["key"].isin(keys)]
    inst = sub[sub["source"] == "cand"].groupby("key")["cand_id"].apply(set).to_dict()
    v2c, v2g = compute_v2(ctx, set(inst), inst, gt_targets_of(sub), ex)
    out = {"n_images": len(keys)}
    for src, ref, idc in (("cand", v2c, "cand_id"), ("gt", v2g, "gt_idx")):
        d = sub[sub["source"] == src]
        if d.empty or ref.empty:
            continue
        d = d[["key", "mod", idc]].merge(crop_v2[src][["key", idc] + V2_ALL], on=["key", idc], how="inner")
        m = d.merge(ref[["key", idc] + V2_ALL], on=["key", idc], how="inner", suffixes=("", "_re"))
        res = {"n_rows": int(len(m))}
        for mod, cols in V2_MOD.items():
            mm = m[m["mod"] == mod]
            if mm.empty:
                continue
            per = {}
            for c in cols:
                a_ = (mm[c] - mm[c + "_re"]).abs().to_numpy(np.float64)
                a_ = a_[np.isfinite(a_)]
                if a_.size:
                    per[c] = {"med": round(float(np.median(a_)), 5), "p95": round(float(np.percentile(a_, 95)), 5),
                              "max": round(float(a_.max()), 5), "frac_gt_1e-3": round(float((a_ > 1e-3).mean()), 4)}
            res[mod] = per
        out[src] = res
    return out


def build(kind: str, v2_mode: str | None = None, n_check: int | None = None):
    """-> (feature table, info dict)."""
    cand, crop = S.load_upstream(kind)
    scope = S.stems_in_scope(kind)
    if scope is not None:
        cand = cand[cand["stem"].isin(scope)]
        crop = crop[crop["stem"].isin(scope)]
    p4 = S.s4()
    fp = p4["features"]
    min_p = float(p4["vlm"]["min_p_anom"])
    with C.timed(f"stage4_features.{kind}.context"):
        ctx = ImageContext(cand, crop)
    cf = _crop_feats(crop)
    rows = []
    # ---- candidate rows (OOF + test)
    cc = cand.merge(cf[cf["source"] == "cand"].drop(columns=["source", "gt_idx"]), on=["key", "cand_id"], how="inner")
    cc = cc[cc["p_anom"] >= min_p]
    min_iou = float(p4["clf"]["cand_min_iou"])
    for r in cc.itertuples(index=False):
        lab = C.ANOM[r.mod]
        cause = None
        if kind == "oof" and getattr(r, "gt_label", None) == lab and float(r.gt_iou) >= min_iou:
            cause = r.gt_cause if isinstance(r.gt_cause, str) and r.gt_cause else None
        rows.append({"key": r.key, "split": r.split, "mod": r.mod, "stem": r.stem, "source": "cand",
                     "cand_id": int(r.cand_id), "gt_idx": -1, "label": lab, "cause": cause,
                     "gt_iou": float(r.gt_iou) if kind == "oof" else np.nan, "poly": r.poly})
    # ---- GT rows (OOF only)
    if kind == "oof":
        gt = rb.gt_with_causes(C.load_gt())
        stems_up = set(crop["stem"])
        for key, objs in gt.items():
            split, mod, stem = C.parse_key(key)
            if stem not in stems_up:
                continue
            lab = C.ANOM[mod]
            for gi, o in enumerate(objs):
                if o["label"] != lab:
                    continue
                q = gt_quad(o["points"])
                rows.append({"key": key, "split": split, "mod": mod, "stem": stem, "source": "gt", "cand_id": -1,
                             "gt_idx": gi, "label": lab, "cause": o.get("cause"), "gt_iou": 1.0,
                             "poly": C.poly_to_json(q)})
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"no stage-4 rows for {kind}")
    df["fold"] = [int(C.fold_of()[s]) if sp == "train" else -1 for s, sp in zip(df["stem"], df["split"])]
    # stage-3 features (GT rows: source='gt' rows keyed by gt_idx; cand rows: by cand_id)
    g3 = cf[cf["source"] == "gt"].drop(columns=["source", "cand_id"])
    c3 = cf[cf["source"] == "cand"].drop(columns=["source", "gt_idx"])
    a = df[df["source"] == "gt"].merge(g3, on=["key", "gt_idx"], how="left")
    b = df[df["source"] == "cand"].merge(c3, on=["key", "cand_id"], how="left")
    df = pd.concat([a, b], ignore_index=True)
    info: dict = {}
    with _executor(int(fp["workers"])) as ex:
        # ---- thermal_v2 (instance rows + every module-set member, for the paired-modality maxima)
        src = v2_source_of(crop, v2_mode or str(fp["v2_source"]))
        info["v2_source"] = src
        inst = df[df["source"] == "cand"].groupby("key")["cand_id"].apply(set).to_dict()
        with C.timed(f"stage4_features.{kind}.v2_{src}"):
            if src == "crop":
                v2c, v2g = v2_from_crop(crop)
                n_check = int(fp["v2_check_images"]) if n_check is None else int(n_check)
                if n_check > 0:
                    info["v2_check"] = v2_check(ctx, df, {"cand": v2c, "gt": v2g}, n_check, ex, kind)
            else:
                v2c, v2g = compute_v2(ctx, set(ctx.by_key), inst, gt_targets_of(df), ex)
        v2c, v2g = add_v2_score(v2c), add_v2_score(v2g)
        ctx.attach_v2(v2c)
        a = df[df["source"] == "gt"].merge(v2g, on=["key", "gt_idx"], how="left")
        b = df[df["source"] == "cand"].merge(v2c, on=["key", "cand_id"], how="left")
        df = _mask_other_mod(pd.concat([a, b], ignore_index=True))
        if "tv_mode" in df.columns:
            info["tv_mode"] = {f"{m}/{s_}": {str(k): int(v) for k, v in g["tv_mode"].value_counts().items()}
                               for (m, s_), g in df.groupby(["mod", "source"])}
        # ---- IR GT round-trip twins for the cause classifier (OOF only)
        if kind == "oof":
            with C.timed(f"stage4_features.{kind}.rt_twins"):
                rt = rt_twin_table(ctx, df, ex)
            C.save_df(rt, S.FEAT_RT)
            info["rt_twins"] = int(len(rt))
        info["rows_missing_v2"] = {m: int(df.loc[df["mod"] == m, V2_MOD[m][0]].isna().sum()) for m in C.MODS}
        # ---- geometry + image + paired context
        extra = []
        for r in df.itertuples(index=False):
            q = C.poly_from_json(r.poly)
            g = quad_geom(q, C.IMG_WH[r.mod])
            f = {k: v for k, v in g.items() if not k.startswith("_")}
            f.update(ctx.image_feats(r.key, q, g["_area"]))
            f.update(ctx.paired_feats(r.key, f["i_n_mod"]))
            extra.append(f)
        df = pd.concat([df, pd.DataFrame(extra)], axis=1)
        # ---- image descriptors (IR thermal / EO texture), parallel over images
        tasks = []
        for (split, mod, stem), g in df.groupby(["split", "mod", "stem"], sort=False):
            tasks.append((split, mod, stem, [(int(i), C.poly_from_json(s)) for i, s in zip(g.index, g["poly"])], fp))
        res = {}
        with C.timed(f"stage4_features.{kind}.descriptors"):
            for part in ex.map(_desc_job, tasks, chunksize=4):
                res.update(dict(part))
    desc = pd.DataFrame.from_dict(res, orient="index").reindex(df.index)
    for k in T_KEYS + E_KEYS + ["g_fg_frac"]:
        if k not in desc:
            desc[k] = np.nan
    df = pd.concat([df, desc[T_KEYS + E_KEYS + ["g_fg_frac"]]], axis=1)
    lr_px = float(TV.PARAMS["low_res_px"])
    df["grp_low_res"] = np.where(df["mod"] == "IR", df["low_res_flag"],
                                 (np.exp(df["g_log_short"]) < lr_px).astype(float))
    pal = _palette_info()
    df["x_ir_pseudo"] = [float(bool((pal.get(C.key_of(sp, "IR", st)) or {}).get("pseudo", False)))
                         for sp, st in zip(df["split"], df["stem"])]
    df = df.sort_values(["split", "mod", "stem", "source", "cand_id", "gt_idx"]).reset_index(drop=True)
    return df, info


COMMON_PRE = ("s3_", "p_anom", "emb_", "ctx_", "g_", "i_", "pc_", "pair_")
MOD_PRE = {"IR": ("t_", "v2_", "geo_", "low_res_flag"), "EO": ("e_", "eo_")}


def feature_columns(df: pd.DataFrame, mod: str, drop=()) -> list:
    """Numeric model features for one modality (columns that are not all-NaN for it), minus `drop` (names or
    prefixes)."""
    pre = COMMON_PRE + MOD_PRE[mod]
    drop = tuple(drop or ())
    sub = df[df["mod"] == mod]
    cols = [c for c in df.columns if c.startswith(pre) and pd.api.types.is_numeric_dtype(df[c])
            and not (drop and c.startswith(drop))]
    return [c for c in cols if sub[c].notna().any()]


def summarize(df: pd.DataFrame) -> dict:
    out = {"n_rows": int(len(df)), "by": {}}
    for (mod, src), g in df.groupby(["mod", "source"]):
        d = {"n": int(len(g)), "n_with_cause": int(g["cause"].notna().sum()),
             "cause_counts": {k: int(v) for k, v in g["cause"].value_counts().items()},
             "n_features": len(feature_columns(df, mod)),
             "n_low_res": int((g["grp_low_res"] == 1).sum()) if "grp_low_res" in g else None}
        num = [c for c in ("i_n_mod", "pair_max_p", "pair_n_anom", "g_aspect", "g_rel_area", "t_hot_frac",
                           "t_ext_long", "t_elong", "t_hot_cells", "e_dark_frac", "e_edge", "v2_dself", "v2_zknn",
                           "v2_sat_frac", "v2_score", "geo_hot_area_frac", "geo_through_long", "geo_axis_ratio",
                           "geo_through_short", "geo_n_blobs_norm", "low_res_flag", "eo_rel_L_z", "eo_highlight_frac",
                           "pair_v2_zknn_max", "pair_eo_absz_max")
               if c in g and g[c].notna().any()]
        if "cause" in g and g["cause"].notna().any():
            d["means_by_cause"] = {c: {k: round(float(v), 4) for k, v in gg[num].mean().items()}
                                   for c, gg in g.groupby("cause")}
        out["by"][f"{mod}/{src}"] = d
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--kinds", default="oof,test")
    ap.add_argument("--v2-source", default=None, choices=["auto", "crop", "compute"],
                    help="override stage4.features.v2_source")
    ap.add_argument("--v2-check", type=int, default=None, help="crop path: #images re-computed for the check (0=off)")
    args = ap.parse_args()
    old = (C.read_json(S.REPORT).get("features", {}) if S.REPORT.exists() else {})
    summ = {}
    for kind in args.kinds.split(","):
        if S.FEAT[kind].exists() and not args.force:
            print(f"{S.FEAT[kind]} exists (use --force)")
            summ[kind] = {**(old.get(kind) or {}), **summarize(C.load_df(S.FEAT[kind]))}
            continue
        with C.timed(f"stage4_features.{kind}"):
            df, info = build(kind, args.v2_source, args.v2_check)
            C.save_df(df, S.FEAT[kind])
        summ[kind] = {**summarize(df), **info}
        print(f"{kind}: {len(df)} rows -> {S.FEAT[kind]}  (thermal_v2 source: {info.get('v2_source')}, "
              f"missing v2 {info.get('rows_missing_v2')})")
        if "v2_check" in info:
            ck = info["v2_check"]
            worst = {f"{src}/{m}": max((v["max"] for v in ck[src][m].values()), default=None)
                     for src in ("cand", "gt") if src in ck for m in C.MODS if m in ck[src]}
            print(f"  v2 check vs the stage-3 rule (recomputed) on {ck['n_images']} images: worst max|diff| {worst} "
                  f"(details: stage4_report.json['features']['{kind}']['v2_check'])")
    S.report_update("features", {**old, **summ})
    if not C.SMOKE and all(S.FEAT[k].exists() for k in ("oof", "test")):
        C.mark_done(S.done_flag("FEATURES"), {k: v["n_rows"] for k, v in summ.items()})


if __name__ == "__main__":
    main()
