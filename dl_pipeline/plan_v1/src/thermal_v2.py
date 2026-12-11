# -*- coding: utf-8 -*-
"""Module-level physical features: IR 「末端亮點 v2」 + scale-free hot-region geometry, EO relative brightness.

PLAN.md 策略 1.2 (末端亮點 v1 -> v2), 策略 3 (Tabular-Visual Late Fusion feature lists), 策略 5.3/5.4
(geometry for the cause classifier, high-confidence v2 signal for cliff-safe recall).
Pure numpy / cv2 / shapely (+ pandas for the returned frame); no torch; no file IO except the
`load_image` / `features_for_image` convenience loaders.  Safe in multiprocessing workers.
Validation numbers / recommendations: diagnostics/thermal_v2_validation.{json,md} (src/stage1b_thermal_v2.py).

Public API
----------
    ir_module_features(gray, quads, mask=None, params=None, inset=True) -> DataFrame (one row per quad, same order)
    eo_module_features(rgb, quads, mask=None, params=None, inset=True)  -> DataFrame
    load_image(split, mod, stem) -> (img, mask)     IR: cache/ir_gray (uint8 HxW), EO: RAW rgb; mask = cache/masks
    features_for_image(split, mod, stem, quads, params=None, image=None) -> DataFrame
    v2_score(df, ecdf=None) -> np.ndarray           recommended unsupervised hotspot score (see V2_SCORE_DOC)
    build_ecdf(df) / load_ecdf() / ecdf_transform   label-free reference ECDF used by v2_score
    FEATURE_COLS_IR, FEATURE_COLS_EO                model-input columns (no diag_*, no v1_*, no absolute levels)
    module_sides(pts) -> (short, long);  inset_for(short) -> px;  module_pixels(...);  rectified_hot(...)

Per-module pixel set (shared by IR and EO)
------------------------------------------
polygon in image coords (labelme continuous convention: pixel (i,j) spans [i,i+1) x [j,j+1); a 2-point
polygon is the axis-aligned box) -> inset by d px with shapely buffer(-d, mitre) where
d = 2 if short side >= 40 px, 1 if >= 12 px, else 0 (falls back to the original polygon if the inset is
empty / < 2 px^2) to exclude aluminium-frame glint and neighbour heat bleed -> exact sub-pixel
rasterisation inside the polygon bbox only: pixel (i,j) belongs to the module iff its centre (i+.5, j+.5) is
inside the float polygon (vectorised crossing number; cv2.fillPoly, even with shift=4, adds every pixel the
outline touches = ~0.5 px per side, which on the 9-12 px IR tiles is 15-20 % of the area) ->
AND the foreground mask (fallback to the polygon pixels if < 2 px remain; empty polygon -> centroid px).
Short / long side: mean of opposite edges of the ordered quad (minAreaRect for non-4-point polygons).

IR columns (gray: cache/ir_gray, train raw gray, test pseudo-colour inverted; 0 = background)
---------------------------------------------------------------------------------------------
    inset_px            inset actually used (0 after a fallback)
    v2_peak             TopKMean_{0.5%, min 2 px} of the module pixels           (absolute level; not a model input)
    v2_p50              median of the module pixels                              (absolute level; not a model input)
    v2_dself            v2_peak - v2_p50   模組自身溫升尖峰 (gray units)
    v2_dself_n          v2_dself / max(IQR of all in-mask pixels of the image, 2)  (gain-free; pseudo-colour test IR
                        are AGC-stretched ~1.5-1.8x vs train gray, which inflates the gray-unit columns)
    v2_zknn             (x - median(nbrs)) / max(MAD(nbrs), 2.5) of x = v2_peak over the k nearest OTHER modules by
                        centroid distance (k = 9 default, fewer if the image has fewer modules; 0 if alone)
    v2_zknn_dself       same on x = v2_dself
    v2_zglob            MAD-floored robust z of v2_peak over all modules of the image: (x - med) / max(MAD, 2.5)
    v2_zglob_dself      same on v2_dself
    v2_sat_frac         fraction of module pixels with I >= 250 (高溫飽和像素比)
    geo_hot_area_frac   hot ∩ module / module, hot = I > thr, thr = min(max(ref, v2_p50 + 4), 254) (the 254 cap keeps
                        saturated images from having no hot pixel).  ref = PARAMS["hot_ref"] (hot_reference): the spec's
                        "P99 of all in-mask pixels of the image" lands INSIDE large hot regions (a bypass-diode 1/3
                        strip covers > 1 % of the in-mask pixels in 94 % of train cases), so the default is the median
                        over the image's modules of the per-module P99 (chosen on train GT, stage1b validation).
    geo_axis_ratio      sqrt(lambda_min / lambda_max) of the pixel covariance (+1/12 px^2 per axis) of the largest
                        8-connected hot blob, measured in the RECTIFIED module frame (common.rectify of the inset
                        quad, long side horizontal, native resolution: W = clip(long, 32, 256), H = W*short/long):
                        strip -> small, round spot -> ~1
    geo_through_long    fraction of the rectified long axis covered by the projection of the hot pixels
                        (bypass-diode 1/3 strip -> ~1, point -> small)
    geo_through_short   same on the short axis (1/3 strip -> ~1/3, whole-module heating -> ~1)
    geo_n_blobs         number of hot components with area >= max(2 px, 0.1% of the rectified area) (>= 1 if any hot)
    geo_n_blobs_norm    min(geo_n_blobs, 5) / 5
    low_res_flag        1 if short side < 40 px -> geo_axis_ratio / geo_through_* / geo_n_blobs* are forced to 0
                        (geo_hot_area_frac kept) so the model cannot learn "small pixels = some cause".
                        No hot pixel at all -> all shape terms 0 as well.
    v1_p995, v1_zglob   teammate's v1: per-module P99.5 and its robust z over the image's modules with the plain MAD
                        (+1e-6); kept ONLY for the comparison report (explodes when MAD -> 0 on uniform images).
    diag_*              short/long side px, pixel count, mask coverage, thresholds, centroid, raw (un-zeroed) shape
                        terms -- diagnostics, NOT model inputs.

EO columns (RAW EO rgb; LAB L on the 0..100 scale)
--------------------------------------------------
    eo_rel_L            module mean L - median over the image's modules
    eo_rel_L_z          (mean L - median) / max(MAD, 1.0)
    eo_rel_contrast     module std L - median over the image's modules
    eo_highlight_frac   fraction of module pixels with L >= 94 (specular highlight)
    diag_eo_mean_L, diag_eo_std_L, diag_short_side_px, ...

Inference for detector candidates: call features_for_image(split, mod, stem, candidate_quads) per image with ALL
candidates of that image at once (the k-NN / global z's are relative to the other quads passed in; pass the
fused, de-duplicated candidate set, not raw overlapping boxes, or neighbours will be near-copies of the module).
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import pandas as pd

import common as C

PARAMS = {
    "inset_rule": ((40.0, 2.0), (12.0, 1.0)),   # (min short side px, inset px), first match wins, else 0
    "shift_bits": 4,
    "topk_frac": 0.005, "topk_min": 2,
    "knn_k": 9, "mad_floor": 2.5, "v1_eps": 1e-6,
    "sat_level": 250,
    "hot_ref": "modmed_p99",                     # img_p99 (spec) | loo_p99 | modmed_p99 | halfmax, see hot_reference
    "hot_img_q": 99.0, "hot_rise": 4.0, "hot_cap": 254.0,
    "iqr_floor": 2.0,
    "low_res_px": 40.0,
    "rect_min_long": 32, "rect_max_long": 256, "rect_min_short": 8,
    "blob_min_rel": 0.001, "blob_min_px": 2, "blob_cap": 5,
    "eo_highlight_L": 94.0, "eo_mad_floor": 1.0,
}

FEATURE_COLS_IR = ["v2_dself", "v2_dself_n", "v2_zknn", "v2_zknn_dself", "v2_zglob", "v2_zglob_dself", "v2_sat_frac",
                   "geo_hot_area_frac", "geo_axis_ratio", "geo_through_long", "geo_through_short", "geo_n_blobs_norm",
                   "low_res_flag"]
FEATURE_COLS_EO = ["eo_rel_L", "eo_rel_L_z", "eo_rel_contrast", "eo_highlight_frac"]
SHAPE_COLS = ["geo_axis_ratio", "geo_through_long", "geo_through_short", "geo_n_blobs", "geo_n_blobs_norm"]

IR_COLUMNS = (["inset_px", "v2_peak", "v2_p50"] + FEATURE_COLS_IR[:7] + ["geo_hot_area_frac"] + SHAPE_COLS
              + ["low_res_flag", "v1_p995", "v1_zglob",
                 "diag_short_side_px", "diag_long_side_px", "diag_n_px", "diag_mask_frac", "diag_cx", "diag_cy",
                 "diag_hot_thr", "diag_img_p99", "diag_img_iqr", "diag_rect_w", "diag_rect_h"]
              + [f"diag_raw_{c}" for c in SHAPE_COLS[:4]])
EO_COLUMNS = (["inset_px"] + FEATURE_COLS_EO
              + ["diag_eo_mean_L", "diag_eo_std_L", "diag_short_side_px", "diag_long_side_px", "diag_n_px",
                 "diag_mask_frac", "diag_cx", "diag_cy"])

V2_SCORE_DOC = ("v2_score = mean(ECDF_train(v2_dself), ECDF_train(v2_zknn)) + 0.5*v2_sat_frac; reference quantiles in "
                "cache/thermal_v2_ecdf.json (see diagnostics/thermal_v2_validation.md)")


def _p(params):
    return {**PARAMS, **(params or {})}


# ----------------------------------------------------------------------------- geometry helpers
def _poly_pts(pts) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(p) == 2:
        (x0, y0), (x1, y1) = p
        x0, x1, y0, y1 = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
        p = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
    return p


def module_sides(pts) -> tuple:
    """(short, long) side length in px: mean of opposite edges of the ordered quad; minAreaRect otherwise."""
    p = _poly_pts(pts)
    if len(p) == 4:
        q = C.order_quad(p)
        e = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
        a, b = 0.5 * (e[0] + e[2]), 0.5 * (e[1] + e[3])
    elif len(p) >= 3:
        (_, _), (a, b), _ = cv2.minAreaRect(p.astype(np.float32))
    else:
        a = b = 0.0
    return float(min(a, b)), float(max(a, b))


def inset_for(short: float, params=None) -> float:
    for thr, d in _p(params)["inset_rule"]:
        if short >= thr:
            return float(d)
    return 0.0


def inset_polygon(pts, d: float):
    """(inset polygon (M,2), inset actually used). Mitre-joined negative buffer; falls back to the input polygon
    when d <= 0 or the inset is empty / degenerate (< 2 px^2). MultiPolygon -> largest part."""
    p = _poly_pts(pts)
    if d <= 0 or len(p) < 3:
        return p, 0.0
    g = C.to_shapely(p)
    if g.is_empty:
        return p, 0.0
    h = g.buffer(-float(d), join_style=2, mitre_limit=5.0)
    if h.geom_type != "Polygon":
        parts = [x for x in getattr(h, "geoms", []) if x.geom_type == "Polygon"]
        h = max(parts, key=lambda x: x.area) if parts else None
    if h is None or h.is_empty or h.area < 2.0:
        return p, 0.0
    return np.asarray(h.exterior.coords[:-1], dtype=np.float64), float(d)


def _centroid(p: np.ndarray) -> np.ndarray:
    if len(p) >= 3:
        g = C.to_shapely(p)
        if not g.is_empty and g.area > 0:
            c = g.centroid
            return np.array([c.x, c.y], dtype=np.float64)
    return p.mean(axis=0)


def _inside_centres(poly: np.ndarray, x0: int, x1: int, y0: int, y1: int) -> np.ndarray:
    """bool (y1-y0, x1-x0): pixel centres (i+0.5, j+0.5) strictly inside the polygon (vectorised crossing number,
    half-open in y). Exact sub-pixel rasterisation; cv2.fillPoly (even with shift) also includes every pixel the
    outline touches (~0.5 px too much per side: an exact 10x8 px box becomes 11x9)."""
    xs = np.arange(x0, x1, dtype=np.float64) + 0.5
    ys = np.arange(y0, y1, dtype=np.float64) + 0.5
    inside = np.zeros((len(ys), len(xs)), bool)
    for (xa, ya), (xb, yb) in zip(poly, np.roll(poly, -1, axis=0)):
        if ya == yb:
            continue
        cross = (ya > ys) != (yb > ys)
        if not cross.any():
            continue
        xint = xa + (xb - xa) * (ys - ya) / (yb - ya)
        inside[cross] ^= xs[None, :] < xint[cross, None]
    return inside


def module_pixels(shape, mask, poly: np.ndarray, shift_bits: int = 4):
    """Rasterise one polygon inside its bbox -> ((y0, y1, x0, x1), sel bool (y1-y0, x1-x0), mask_frac).
    sel = polygon ∩ mask (polygon only if < 2 px survive the mask; centroid pixel if the polygon is empty).
    shift_bits is unused (kept for API stability; see _inside_centres)."""
    H, W = shape
    x0 = max(int(math.floor(poly[:, 0].min())), 0)
    x1 = min(int(math.ceil(poly[:, 0].max())) + 1, W)
    y0 = max(int(math.floor(poly[:, 1].min())), 0)
    y1 = min(int(math.ceil(poly[:, 1].max())) + 1, H)
    loc = None
    if x1 > x0 and y1 > y0 and len(poly) >= 3:
        loc = _inside_centres(poly, x0, x1, y0, y1)
    if loc is None or not loc.any():                      # degenerate: centroid pixel
        cx, cy = _centroid(poly)
        xi, yi = int(np.clip(math.floor(cx), 0, W - 1)), int(np.clip(math.floor(cy), 0, H - 1))
        return (yi, yi + 1, xi, xi + 1), np.ones((1, 1), bool), float(mask[yi, xi]) if mask is not None else 1.0
    if mask is None:
        return (y0, y1, x0, x1), loc, 1.0
    sel = loc & mask[y0:y1, x0:x1]
    n_loc, n_sel = int(loc.sum()), int(sel.sum())
    frac = n_sel / n_loc
    return (y0, y1, x0, x1), (sel if n_sel >= 2 else loc), frac


def _rect_quad(poly: np.ndarray) -> np.ndarray:
    return C.order_quad(poly) if len(poly) == 4 else C.quad_from_points(poly)


def rectified_hot(gray32: np.ndarray, poly: np.ndarray, thr: float, params=None):
    """Rectify (common.rectify, long side horizontal, ~native resolution) the module and threshold it.
    Returns (R float32 HxW rectified intensity, hot bool HxW)."""
    p = _p(params)
    quad = _rect_quad(poly)
    short, long_ = module_sides(quad)
    W = int(np.clip(round(long_), p["rect_min_long"], p["rect_max_long"]))
    Hh = int(np.clip(round(W * short / max(long_, 1e-6)), p["rect_min_short"], W))
    R = C.rectify(gray32, quad, (W, Hh))
    return R, R > thr


def hot_geometry(hot: np.ndarray, params=None) -> dict:
    """Scale-free shape of a rectified hot map (long axis = x). All shape terms 0 when there is no hot pixel."""
    p = _p(params)
    out = {"geo_axis_ratio": 0.0, "geo_through_long": 0.0, "geo_through_short": 0.0, "geo_n_blobs": 0}
    if not hot.any():
        return out
    n, lab, st, _ = cv2.connectedComponentsWithStats(hot.astype(np.uint8), connectivity=8)
    areas = st[1:, cv2.CC_STAT_AREA]
    big = int(np.argmax(areas)) + 1
    ys, xs = np.nonzero(lab == big)
    xy = np.stack([xs, ys]).astype(np.float64)
    cov = (np.cov(xy, bias=True) if xy.shape[1] >= 2 else np.zeros((2, 2))) + np.eye(2) / 12.0
    ev = np.linalg.eigvalsh(cov)
    min_a = max(float(p["blob_min_px"]), float(p["blob_min_rel"]) * hot.size)
    out["geo_axis_ratio"] = float(np.sqrt(max(ev[0], 0.0) / ev[1]))
    out["geo_through_long"] = float(hot.any(axis=0).mean())
    out["geo_through_short"] = float(hot.any(axis=1).mean())
    out["geo_n_blobs"] = max(int((areas >= min_a).sum()), 1)
    return out


# ----------------------------------------------------------------------------- robust statistics
def _mad(x: np.ndarray, axis=None):
    """(unscaled MAD, median) over all entries (axis=None, floats) or along `axis` (arrays)."""
    if axis is None:
        med = float(np.median(x))
        return float(np.median(np.abs(x - med))), med
    med = np.median(x, axis=axis, keepdims=True)
    return np.median(np.abs(x - med), axis=axis), np.squeeze(med, axis=axis)


def robust_z(x: np.ndarray, floor: float | None, eps: float = 1e-6) -> np.ndarray:
    """(x - median) / max(MAD, floor) over all entries (floor=None -> plain MAD + eps, i.e. v1). MAD unscaled."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return x
    mad, med = _mad(x)
    den = max(mad, float(floor)) if floor is not None else mad + eps
    return (x - med) / den


def knn_robust_z(x: np.ndarray, cen: np.ndarray, k: int, floor: float) -> np.ndarray:
    """Robust z of x[i] vs its k nearest OTHER entries by centroid distance (k capped at n-1; 0 if n == 1).
    Neighbours tied with the k-th distance are all included, so the result does not depend on the input order."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n <= 1:
        return np.zeros(n)
    kk = int(min(k, n - 1))
    D = np.linalg.norm(cen[:, None, :] - cen[None, :, :], axis=2)
    np.fill_diagonal(D, np.inf)
    dk = np.partition(D, kk - 1, axis=1)[:, kk - 1]
    near = D <= dk[:, None] * (1.0 + 1e-9) + 1e-9
    out = np.empty(n)
    for i in range(n):
        nb = x[near[i]]
        mad, med = _mad(nb)
        out[i] = (x[i] - med) / max(mad, floor)
    return out


def _topk_mean(v: np.ndarray, frac: float, kmin: int) -> float:
    n = v.size
    k = min(n, max(int(kmin), int(math.ceil(frac * n))))
    return float(np.partition(v, n - k)[n - k:].mean())


# ----------------------------------------------------------------------------- IR
def _empty(cols):
    return pd.DataFrame({c: pd.Series(dtype="float64") for c in cols})


def ir_module_features(gray: np.ndarray, quads, mask=None, params=None, inset: bool = True) -> pd.DataFrame:
    """IR 末端亮點 v2 + geometry features, one row per polygon (same order). See module docstring.
    gray: uint8 HxW (or HxWx3 -> channel 0) inverted IR gray; quads: iterable of (N,2) polygons in image px;
    mask: bool HxW foreground (default gray > 14); inset=False disables the polygon inset (ablation only)."""
    p = _p(params)
    I = np.asarray(gray)
    if I.ndim == 3:
        I = I[..., 0]
    if I.dtype != np.uint8:
        I = np.clip(np.rint(I), 0, 255).astype(np.uint8)
    H, W = I.shape
    mask = (I > C.BLACK_THR) if mask is None else np.asarray(mask, dtype=bool)
    quads = list(quads)
    if not quads:
        return _empty(IR_COLUMNS)
    vm = I[mask]
    if vm.size:
        img_p99, p25, p75 = (float(v) for v in np.percentile(vm, [p["hot_img_q"], 25, 75]))
    else:
        img_p99, p25, p75 = 255.0, 0.0, 0.0
    img_iqr = max(p75 - p25, float(p["iqr_floor"]))
    I32 = I.astype(np.float32)
    # ---- pass 1: pixel sets + level statistics
    mods, rows = [], []
    for pts in quads:
        poly0 = _poly_pts(pts)
        short, long_ = module_sides(poly0)
        d = inset_for(short, p) if inset else 0.0
        poly, d_used = inset_polygon(poly0, d)
        (y0, y1, x0, x1), sel, mfrac = module_pixels((H, W), mask, poly, p["shift_bits"])
        v8 = I[y0:y1, x0:x1][sel]
        v = v8.astype(np.float32)
        peak = _topk_mean(v, p["topk_frac"], p["topk_min"])
        p50 = float(np.median(v))
        cen = _centroid(poly0)
        mods.append((poly, v, v8))
        rows.append({"inset_px": d_used, "v2_peak": peak, "v2_p50": p50, "v2_dself": peak - p50,
                     "v2_sat_frac": float((v >= p["sat_level"]).mean()),
                     "v1_p995": float(np.percentile(v, 99.5)), "_p99": float(np.percentile(v, 99.0)),
                     "diag_short_side_px": short, "diag_long_side_px": long_, "diag_n_px": int(v.size),
                     "diag_mask_frac": mfrac, "diag_cx": float(cen[0]), "diag_cy": float(cen[1]),
                     "diag_img_p99": img_p99, "diag_img_iqr": img_iqr})
    # ---- hot reference level per module (see hot_reference)
    ref = hot_reference(p["hot_ref"], I, mask, img_p99, rows, mods, p)
    # ---- pass 2: hot pixels + geometry
    for r, (poly, v, _), ref_i in zip(rows, mods, ref):
        thr = float(min(max(ref_i, r["v2_p50"] + p["hot_rise"]), p["hot_cap"]))
        r["diag_hot_thr"] = thr
        r["geo_hot_area_frac"] = float((v > thr).mean())
        if len(poly) >= 3:
            R, hot = rectified_hot(I32, poly, thr, p)
            g = hot_geometry(hot, p)
            r["diag_rect_w"], r["diag_rect_h"] = R.shape[1], R.shape[0]
        else:
            g = hot_geometry(np.zeros((1, 1), bool), p)
            r["diag_rect_w"] = r["diag_rect_h"] = 0
        low = r["diag_short_side_px"] < p["low_res_px"]
        r["low_res_flag"] = int(low)
        for c in SHAPE_COLS[:4]:
            r[f"diag_raw_{c}"] = g[c]
            r[c] = 0 if low else g[c]
        r["geo_n_blobs_norm"] = min(r["geo_n_blobs"], p["blob_cap"]) / float(p["blob_cap"])
    df = pd.DataFrame(rows)
    cen = df[["diag_cx", "diag_cy"]].to_numpy()
    k, fl = int(p["knn_k"]), float(p["mad_floor"])
    df["v2_dself_n"] = df["v2_dself"] / img_iqr
    df["v2_zknn"] = knn_robust_z(df["v2_peak"].to_numpy(), cen, k, fl)
    df["v2_zknn_dself"] = knn_robust_z(df["v2_dself"].to_numpy(), cen, k, fl)
    df["v2_zglob"] = robust_z(df["v2_peak"].to_numpy(), fl)
    df["v2_zglob_dself"] = robust_z(df["v2_dself"].to_numpy(), fl)
    df["v1_zglob"] = robust_z(df["v1_p995"].to_numpy(), None, p["v1_eps"])
    return df[IR_COLUMNS]


def hot_reference(kind: str, I: np.ndarray, mask: np.ndarray, img_p99: float, rows: list, mods: list,
                  p: dict) -> np.ndarray:
    """Per-module reference level of the hot threshold thr_i = min(max(ref_i, p50_i + 4), 254):
      img_p99     P99 of all in-mask pixels of the image (the PLAN/spec definition).  Breaks when a hot region
                  covers > 1 % of the in-mask pixels (true for 94 % of the bypass-diode strips and all
                  hotspot_0/3 modules in train IR): the threshold then lands inside the hot region itself.
      loo_p99     P99 of the in-mask pixels OUTSIDE this module (leave-one-out, via 256-bin histograms);
                  still polluted when another hot module of the same image covers > 1 %.
      modmed_p99  median over the image's modules of the per-module P99 = the hottest-1 % level of a typical
                  module; robust while < 50 % of the modules are hot.
      halfmax     p50_i + 0.5 * dself_i (module-relative half maximum; image independent)."""
    n = len(rows)
    if kind == "img_p99":
        return np.full(n, img_p99)
    if kind == "modmed_p99":
        return np.full(n, float(np.median([r["_p99"] for r in rows])))
    if kind == "halfmax":
        return np.array([r["v2_p50"] + 0.5 * r["v2_dself"] for r in rows])
    if kind == "loo_p99":
        h_img = np.bincount(I[mask], minlength=256).astype(np.int64)
        q = float(p["hot_img_q"]) / 100.0
        out = np.empty(n)
        for i, (_, _, v8) in enumerate(mods):
            h = np.maximum(h_img - np.bincount(v8, minlength=256), 0)
            tot = h.sum()
            out[i] = float(np.searchsorted(np.cumsum(h), q * tot)) if tot > 0 else img_p99
        return out
    raise KeyError(f"unknown hot_ref {kind!r}")
    cen = df[["diag_cx", "diag_cy"]].to_numpy()
    k, fl = int(p["knn_k"]), float(p["mad_floor"])
    df["v2_dself_n"] = df["v2_dself"] / img_iqr
    df["v2_zknn"] = knn_robust_z(df["v2_peak"].to_numpy(), cen, k, fl)
    df["v2_zknn_dself"] = knn_robust_z(df["v2_dself"].to_numpy(), cen, k, fl)
    df["v2_zglob"] = robust_z(df["v2_peak"].to_numpy(), fl)
    df["v2_zglob_dself"] = robust_z(df["v2_dself"].to_numpy(), fl)
    df["v1_zglob"] = robust_z(df["v1_p995"].to_numpy(), None, p["v1_eps"])
    return df[IR_COLUMNS]


ECDF_PATH = C.CACHE / "thermal_v2_ecdf.json"
ECDF_COLS = ("v2_dself", "v2_zknn")
_ECDF_LEVELS = np.r_[np.linspace(0.0, 0.95, 951), np.linspace(0.9501, 1.0, 500)]


def build_ecdf(df: pd.DataFrame, cols=ECDF_COLS) -> dict:
    """Label-free reference distribution {col: {"levels": [...], "values": [...]}} (1451 quantiles, dense in the
    top 5 %) of the given feature columns, e.g. over all train IR GT modules (stage1b writes ECDF_PATH)."""
    out = {}
    for c in cols:
        v = df[c].to_numpy(np.float64)
        v = v[np.isfinite(v)]
        out[c] = {"levels": [round(float(x), 5) for x in _ECDF_LEVELS],
                  "values": [round(float(x), 5) for x in np.quantile(v, _ECDF_LEVELS)], "n": int(len(v))}
    return out


_ECDF_CACHE = {}


def load_ecdf(path=None) -> dict:
    import json
    p = str(path or ECDF_PATH)
    if p not in _ECDF_CACHE:
        _ECDF_CACHE[p] = json.loads(open(p, encoding="utf-8").read())
    return _ECDF_CACHE[p]


def ecdf_transform(x: np.ndarray, ref: dict) -> np.ndarray:
    """Reference-ECDF value in [0, 1] of x (piecewise linear between stored quantiles, ties -> mid level)."""
    q = np.asarray(ref["values"], dtype=np.float64)
    lv = np.asarray(ref["levels"], dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    lo = np.searchsorted(q, x, side="left")
    hi = np.searchsorted(q, x, side="right")
    u = np.interp(x, q, lv)                                       # strictly-inside values
    tie = hi > lo                                                 # x equals stored quantile(s)
    u[tie] = 0.5 * (lv[np.clip(lo[tie], 0, len(lv) - 1)] + lv[np.clip(hi[tie] - 1, 0, len(lv) - 1)])
    return u


def v2_score(df: pd.DataFrame, ecdf: dict | None = None, sat_weight: float = 0.5) -> np.ndarray:
    """Recommended unsupervised 末端亮點 v2 hotspot score (no training):
        mean(ECDF_ref(v2_dself), ECDF_ref(v2_zknn)) + sat_weight * v2_sat_frac
    = the teammate's "two-axis" combination (模組自身溫升尖峰 + 空間 k-NN) as a rank mean, plus the planned
    saturation tie-breaker (AGC-clipped pseudo-colour test IR flatten the peaks of hot modules at 255).
    Reference = label-free quantiles of all train IR GT modules (ECDF_PATH, written by stage1b).  Train GT
    (fold-honest ECDF): AUC 0.9945, exact top-k 0.993, FP@recall0.9 -93 % vs v1; on the test-like pseudo-colour
    round trip AUC 0.983 / top-k 0.77 (see diagnostics/thermal_v2_validation.md).  If no reference is available the
    ranks are taken within `df` (transductive; fine for a whole test set, not for a single image).
    Ranking / cliff-safe recall signal, not a calibrated probability; do not transfer absolute thresholds from train
    gray to pseudo-colour test images."""
    if ecdf is None:
        try:
            ecdf = load_ecdf()
        except FileNotFoundError:
            ecdf = None
    if ecdf is None:
        from scipy.stats import rankdata
        base = np.mean([rankdata(df[c].to_numpy(np.float64)) / max(len(df), 1) for c in ECDF_COLS], axis=0)
    else:
        base = np.mean([ecdf_transform(df[c].to_numpy(np.float64), ecdf[c]) for c in ECDF_COLS], axis=0)
    return base + float(sat_weight) * df["v2_sat_frac"].to_numpy(np.float64)


# ----------------------------------------------------------------------------- EO
def eo_module_features(rgb: np.ndarray, quads, mask=None, params=None, inset: bool = True) -> pd.DataFrame:
    """EO relative brightness / contrast / highlight features on the RAW EO rgb (uint8 HxWx3), one row per polygon."""
    p = _p(params)
    H, W = rgb.shape[:2]
    mask = (rgb.max(axis=2) > C.BLACK_THR) if mask is None else np.asarray(mask, dtype=bool)
    quads = list(quads)
    if not quads:
        return _empty(EO_COLUMNS)
    L = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32) * np.float32(100.0 / 255.0)
    rows = []
    for pts in quads:
        poly0 = _poly_pts(pts)
        short, long_ = module_sides(poly0)
        poly, d_used = inset_polygon(poly0, inset_for(short, p) if inset else 0.0)
        (y0, y1, x0, x1), sel, mfrac = module_pixels((H, W), mask, poly, p["shift_bits"])
        v = L[y0:y1, x0:x1][sel]
        cen = _centroid(poly0)
        rows.append({"inset_px": d_used, "diag_eo_mean_L": float(v.mean()), "diag_eo_std_L": float(v.std()),
                     "eo_highlight_frac": float((v >= p["eo_highlight_L"]).mean()),
                     "diag_short_side_px": short, "diag_long_side_px": long_, "diag_n_px": int(v.size),
                     "diag_mask_frac": mfrac, "diag_cx": float(cen[0]), "diag_cy": float(cen[1])})
    df = pd.DataFrame(rows)
    mL = df["diag_eo_mean_L"].to_numpy()
    mad, med = _mad(mL)
    df["eo_rel_L"] = mL - med
    df["eo_rel_L_z"] = (mL - med) / max(mad, float(p["eo_mad_floor"]))
    df["eo_rel_contrast"] = df["diag_eo_std_L"] - float(np.median(df["diag_eo_std_L"]))
    return df[EO_COLUMNS]


# ----------------------------------------------------------------------------- loaders
def ir_gray_path(split: str, stem: str):
    """== stage1_folds_preproc.ir_gray_path (not imported to keep workers light)."""
    return C.CACHE / "ir_gray" / split / f"{stem}.png"


def load_image(split: str, mod: str, stem: str):
    """(img, mask): IR -> cached inverted gray uint8 HxW (computed with preproc.ir_to_gray if the cache is missing),
    EO -> RAW rgb uint8 HxWx3; mask = stage-1 cleaned foreground (bool HxW)."""
    mask = C.load_mask(split, mod, stem)
    if mod == "IR":
        pth = ir_gray_path(split, stem)
        g = cv2.imread(str(pth), cv2.IMREAD_GRAYSCALE) if pth.exists() else None
        if g is None:
            import preproc as P
            g, _ = P.ir_to_gray(C.read_rgb(C.raw_path(split, mod, stem)), mask)
        return g, mask
    return C.read_rgb(C.raw_path(split, mod, stem)), mask


def features_for_image(split: str, mod: str, stem: str, quads, params=None, image=None) -> pd.DataFrame:
    """Features of all `quads` of one image (IR -> ir_module_features on cache/ir_gray, EO -> eo_module_features on
    the RAW EO). `image` = optional preloaded (img, mask) from load_image."""
    img, mask = image if image is not None else load_image(split, mod, stem)
    if mod == "IR":
        return ir_module_features(img, quads, mask, params)
    return eo_module_features(img, quads, mask, params)
