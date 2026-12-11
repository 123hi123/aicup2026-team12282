# -*- coding: utf-8 -*-
"""plan_v2 IR preprocessing (contract: SCHEMAS_V2.md sections 5.2 and 5.3, WP-B).

    scale_quads(split, stem)                  module quads used ONLY to estimate the module size (inherited v1 IR
                                              candidates, label-free, same estimator for train and test)
    module_scale(mask, quads, params)         {"short_med", "long_med", "n_quads", "scale_src"}
    load_scale(split, stem)                   the cached scale of an image (cache/ir_detrend_info.parquet, view orig)
    ir_detrend3(gray, mask, scale, ...)       3-channel detector / classifier input:
                                                ch0 quantile-aligned gray, ch1 locally detrended rise (normalised
                                                convolution with sigma = one module width), ch2 top-hat blobness
    agc_gain(gray, mask, ...)                 deterministic tone curve of the pseudo-colour camera (contrast gain,
                                              median shift, saturation knee)
    agc_sim(gray, mask, rng, ...)             AGC tone curve + palette + JPEG + palette inversion (the test-time path
                                              of the 200 pseudo-colour test IR images)
    eval_copy(stem, gray, mask)               THE deterministic AGC copy of a train image (view "agc")

Pure numpy / cv2 (+ pandas for the inherited candidate table). No file is written here. Safe in pool workers.
Forks of v1 `preproc.ir_thermal3` (-> ir_detrend3) and `preproc.agc_clip` (-> agc_gain / agc_sim).
"""
from __future__ import annotations

import v2common as V  # noqa: F401  (must be the first project import: rule R2)

import math
from functools import lru_cache

import cv2
import numpy as np

import preproc as P
import thermal_v2 as TV

C = V.C
SCALE_KEYS = ("short_med", "long_med", "n_quads", "scale_src")
DETREND_INFO_COLS = ["n_quads", "short_med", "long_med", "scale_src", "sigma_px", "sigma_rel", "iqr", "s_norm",
                     "gain_ch0", "lo", "hi", "d_open", "d_tophat", "ch1_p999", "ch2_p99", "mm_std_pre", "mm_std_post"]
AGC_INFO_COLS = ["k", "k_lo", "k2", "iqr_target", "iqr_pre", "iqr_post", "clip_frac", "frac240_pre", "frac240",
                 "frac245", "frac250", "palette", "quality", "pal_err"]


# ----------------------------------------------------------------------------- parameters
def detrend_params(params: dict | None = None) -> dict:
    """cfg.stage1.detrend with `params` merged on top."""
    return V.deep_merge(V.cfg()["stage1"]["detrend"], params or {})


def agc_params(params: dict | None = None) -> dict:
    """cfg.stage1.agc with `params` merged on top."""
    return V.deep_merge(V.cfg()["stage1"]["agc"], params or {})


def _as_gray(gray: np.ndarray) -> np.ndarray:
    g = np.asarray(gray)
    if g.ndim == 3:
        g = g[..., 0]
    if g.ndim != 2:
        raise ValueError(f"expected an HxW gray image, got shape {np.asarray(gray).shape}")
    if g.dtype != np.uint8:
        g = np.clip(np.rint(g), 0, 255).astype(np.uint8)
    return g


def _as_mask(mask: np.ndarray, shape) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    if m.shape != tuple(shape):
        raise ValueError(f"mask shape {m.shape} != image shape {tuple(shape)}")
    return m


def _odd(x: float, lo: int, hi: int | None = None) -> int:
    """Nearest odd integer >= lo (and <= hi when given; hi itself is lowered to an odd number)."""
    v = max(int(round(x)), int(lo))
    if v % 2 == 0:
        v += 1
    if hi is not None:
        top = int(hi) if int(hi) % 2 == 1 else int(hi) - 1
        v = min(v, max(top, 1))
    return v


# ----------------------------------------------------------------------------- module scale
@lru_cache(maxsize=2)
def _scale_table(split: str) -> dict:
    """stem -> (list of 4x2 float64 quads, f_anom_obb array, cand_id array) from the inherited v1 candidates."""
    import pandas as pd
    if split not in C.SPLIT_NAMES:
        raise ValueError(f"split must be one of {C.SPLIT_NAMES}, got {split!r}")
    path = V.inh(f"v1_eo_det_oof/{'oof' if split == 'train' else 'test'}_candidates.parquet")
    df = pd.read_parquet(path, columns=["mod", "stem", "cand_id", "poly", "f_vote", "mask_frac", "f_anom_obb"])
    q = detrend_params()
    df = df[(df["mod"] == "IR") & (df["f_vote"] >= float(q["scale_min_vote"])) & (df["mask_frac"] >= 0.5)]
    df = df.sort_values(["stem", "cand_id"], kind="stable")
    out = {}
    for stem, d in df.groupby("stem", sort=False):
        quads = [C.poly_from_json(s).reshape(-1, 2) for s in d["poly"]]
        out[stem] = (quads, d["f_anom_obb"].to_numpy(np.float64), d["cand_id"].to_numpy(np.int64))
    return out


def scale_quads(split: str, stem: str) -> list:
    """Module quads used ONLY to estimate the module size of an IR image: IR rows of the inherited v1 candidates
    (split train -> the v1 OOF table) with f_vote >= detrend.scale_min_vote and mask_frac >= 0.5, in cand_id order.
    Label-free; the same estimator for train and test. An image without such a candidate gives []."""
    rec = _scale_table(split).get(stem)
    return list(rec[0]) if rec is not None else []


def scale_quads_info(split: str, stem: str) -> tuple:
    """(quads, f_anom_obb of the v1 candidate behind each quad, v1 cand_id) - same order as scale_quads."""
    rec = _scale_table(split).get(stem)
    if rec is None:
        return [], np.zeros(0, np.float64), np.zeros(0, np.int64)
    return list(rec[0]), rec[1].copy(), rec[2].copy()


def _mask_scale(mask: np.ndarray, q: dict) -> float:
    """Mask fallback of the module short side: area-weighted median over the kept components of 2 * max(DT)."""
    m8 = mask.astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m8, connectivity=8)
    if n <= 1:
        return float(q["scale_min_px"])
    areas = st[1:, cv2.CC_STAT_AREA].astype(np.float64)
    keep = np.nonzero((areas >= float(q["comp_min_area"])) & (areas >= float(q["comp_min_rel"]) * areas.max()))[0]
    if len(keep) == 0:
        return float(q["scale_min_px"])
    dt = cv2.distanceTransform(m8, cv2.DIST_L2, 5)
    width = np.zeros(n, np.float64)
    np.maximum.at(width, lab.ravel(), dt.ravel().astype(np.float64))
    w = 2.0 * width[keep + 1]
    a = areas[keep]
    order = np.argsort(w, kind="stable")
    cum = np.cumsum(a[order])
    med = float(w[order][int(np.searchsorted(cum, 0.5 * cum[-1], side="left"))])
    return float(np.clip(med, float(q["scale_min_px"]), float(q["scale_max_px"])))


def module_scale(mask: np.ndarray, quads: list | None = None, params: dict | None = None) -> dict:
    """-> {"short_med", "long_med", "n_quads", "scale_src"}. With >= detrend.scale_min_quads quads: medians of their
    short / long sides (thermal_v2.module_sides), scale_src "quads". Otherwise the mask fallback (a mask component
    is a whole array, so this is only a last resort): short_med from the distance transform, long_med = 1.5 x."""
    q = detrend_params(params)
    quads = [] if quads is None else list(quads)
    if len(quads) >= max(int(q["scale_min_quads"]), 1):
        sides = np.array([TV.module_sides(x) for x in quads], dtype=np.float64).reshape(-1, 2)
        short, long_ = float(np.median(sides[:, 0])), float(np.median(sides[:, 1]))
        if short > 0 and long_ > 0:
            return {"short_med": short, "long_med": long_, "n_quads": int(len(quads)), "scale_src": "quads"}
    short = _mask_scale(np.asarray(mask, dtype=bool), q)
    return {"short_med": short, "long_med": 1.5 * short, "n_quads": int(len(quads)), "scale_src": "mask"}


@lru_cache(maxsize=1)
def _scale_cache() -> dict:
    p = V.V2_CACHE / "ir_detrend_info.parquet"
    df = V.load_df(p)
    df = df[df["view"] == "orig"]
    return {(sp, st): {"short_med": float(a), "long_med": float(b), "n_quads": int(n), "scale_src": str(s)}
            for sp, st, a, b, n, s in zip(df["split"], df["stem"], df["short_med"], df["long_med"], df["n_quads"],
                                          df["scale_src"])}


def load_scale(split: str, stem: str) -> dict:
    """The module scale of an image as stored by S1_cache (cache/ir_detrend_info.parquet, view orig). AGC copies,
    training twins and pl_agc twins pass it to ir_detrend3 so that both views share sigma and the SEs."""
    try:
        return dict(_scale_cache()[(split, stem)])
    except KeyError:
        raise KeyError(f"no module scale for ({split}, {stem}) in {V.V2_CACHE / 'ir_detrend_info.parquet'} "
                       f"(produced by S1_cache; was it run with --limit or for another split?)") from None


# ----------------------------------------------------------------------------- ir_detrend3
def _blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur (BORDER_REFLECT). Large sigmas are evaluated on an area-averaged grid (factor sigma // 12):
    the smoothed fields have no detail below sigma, and a full-resolution sigma = 300 px kernel costs ~1 s."""
    f = int(sigma // 12)
    if f <= 1:
        return cv2.GaussianBlur(img, (0, 0), float(sigma), borderType=cv2.BORDER_REFLECT)
    H, W = img.shape
    h, w = max(int(math.ceil(H / f)), 2), max(int(math.ceil(W / f)), 2)
    small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), float(sigma) * w / W, sigmaY=float(sigma) * h / H,
                             borderType=cv2.BORDER_REFLECT)
    return cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)


def local_background(g: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Normalised convolution B = G_sigma(g * M) / max(G_sigma(M), 1e-3) (float32 HxW)."""
    mf = mask.astype(np.float32)
    num = _blur(g * mf, sigma)
    den = _blur(mf, sigma)
    return num / np.maximum(den, 1e-3)


def _module_medians(values: list, mask: np.ndarray, quads: list) -> list:
    """Per-quad medians of each array of `values` over the quad's in-mask pixels (exact rasterisation)."""
    out = [[] for _ in values]
    shape = mask.shape
    for qd in quads:
        poly = np.asarray(qd, dtype=np.float64).reshape(-1, 2)
        if len(poly) < 3:
            continue
        (y0, y1, x0, x1), sel, _ = TV.module_pixels(shape, mask, poly)
        if not sel.any():
            continue
        for k, arr in enumerate(values):
            out[k].append(float(np.median(arr[y0:y1, x0:x1][sel])))
    return out


def _nan_info(scale: dict) -> dict:
    info = {k: scale.get(k) for k in SCALE_KEYS}
    info.update({k: float("nan") for k in DETREND_INFO_COLS if k not in SCALE_KEYS})
    info["d_open"] = info["d_tophat"] = 0
    return info


def ir_detrend3(gray: np.ndarray, mask: np.ndarray, scale: dict | None = None, params: dict | None = None,
                return_info: bool = False, quads: list | None = None):
    """HxWx3 uint8, background 0 in every channel; channel order [ch0, ch1, ch2]. params = cfg.stage1.detrend.

      ch0  quantile-aligned gray: in-mask q_lo / q_hi mapped to t_lo / t_hi with a clipped gain; in-mask >= 15
      ch1  local detrended rise 128 + rise_scale * (g - B) / s_norm, B = normalised Gaussian convolution with
           sigma = sigma_mult * short_med (one module width); in-mask >= 1
      ch2  blobness blob_scale * TH / s_norm, TH = white top-hat (SE d_tophat) of the gray after an opening
           (SE d_open: junction-box dots) and a closing (inter-module gaps)

    s_norm = clip(in-mask IQR / 1.349, s_norm_min, s_norm_max) is the camera-gain proxy shared by ch1 and ch2.
    scale=None -> module_scale(mask, None) (mask fallback). AGC copies / training twins pass the ORIG image's scale.
    `quads` (optional, diagnostics only): the scale quads; fills the warm-zone statistics mm_std_pre / mm_std_post
    (std over the quads of the per-module median of g / of g - B) of the returned info. They never change the image.
    """
    q = detrend_params(params)
    g8 = _as_gray(gray)
    M = _as_mask(mask, g8.shape)
    out = np.zeros(g8.shape + (3,), np.uint8)
    if scale is None:
        scale = module_scale(M, None, q)
    missing = [k for k in ("short_med", "long_med") if k not in scale]
    if missing:
        raise KeyError(f"ir_detrend3: scale dict lacks {missing} (expected the module_scale / load_scale dict)")
    scale = {"n_quads": 0, "scale_src": "given", **scale}
    if not M.any():
        return (out, _nan_info(scale)) if return_info else out
    short_med, long_med = float(scale["short_med"]), float(scale["long_med"])
    g = g8.astype(np.float32)
    v = g[M]
    lo, p25, p50, p75, hi = (float(x) for x in np.percentile(v, [float(q["q_lo"]), 25.0, 50.0, 75.0,
                                                                  float(q["q_hi"])]))
    iqr = max(p75 - p25, float(q["iqr_floor"]))
    s_norm = float(np.clip(iqr / 1.349, float(q["s_norm_min"]), float(q["s_norm_max"])))
    # ---- ch0
    ch0_mode = str(q.get("ch0_mode", "raw"))
    if ch0_mode == "raw":        # no global tone change on IR (validation: full-image stretch costs hotspot F1)
        a = 1.0
        ch0 = np.clip(g, 15, 255)
    elif ch0_mode == "align":
        a = float(np.clip((float(q["t_hi"]) - float(q["t_lo"])) / max(hi - lo, float(q["span_min"])),
                          float(q["gain_min"]), float(q["gain_max"])))
        ch0 = np.clip(np.rint(float(q["t_lo"]) + a * (g - lo)), 15, 255)
    else:
        raise ValueError(f"stage1.detrend.ch0_mode must be 'raw' or 'align', got {ch0_mode!r}")
    # ---- ch1
    sigma = float(np.clip(float(q["sigma_mult"]) * short_med, float(q["sigma_min_px"]), float(q["sigma_max_px"])))
    R = g - local_background(g, M, sigma)
    ch1f = np.clip(128.0 + float(q["rise_scale"]) * R / s_norm, 1, 255)
    ch1 = np.rint(ch1f)
    # ---- ch2
    gf = g.copy()
    gf[~M] = p50
    d1 = _odd(float(q["open_rel"]) * short_med, 3, int(q["open_max_px"]))
    d2 = _odd(float(q["tophat_rel"]) * short_med, 7)
    dc = _odd(float(q["gap_close_rel"]) * short_med, 3, int(q["gap_close_max_px"]))
    go = cv2.morphologyEx(gf, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d1, d1)))
    # the dark inter-module gaps are closed first: otherwise every module is a bright rectangle on a dark grid and
    # the round top-hat SE lights up its four corners (measured: the corners, not the hotspots, set ch2's P99)
    go = cv2.morphologyEx(go, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dc, dc)))
    th = go - cv2.morphologyEx(go, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d2, d2)))
    ch2f = np.clip(float(q["blob_scale"]) * np.maximum(th, 0.0) / s_norm, 0, 255)
    ch2 = np.rint(ch2f)
    for c, ch in enumerate((ch0, ch1, ch2)):
        out[..., c][M] = ch[M].astype(np.uint8)
    if not return_info:
        return out
    info = {"n_quads": int(scale["n_quads"]), "short_med": short_med, "long_med": long_med,
            "scale_src": str(scale["scale_src"]), "sigma_px": sigma, "sigma_rel": sigma / max(short_med, 1e-6),
            "iqr": iqr, "s_norm": s_norm, "gain_ch0": a, "lo": lo, "hi": hi, "d_open": int(d1), "d_tophat": int(d2),
            # amplitudes are measured before the uint8 rounding (a median of small integers would make the 15 %
            # amplitude gate a quantisation lottery)
            "ch1_p999": float(np.percentile(ch1f[M], 99.9)), "ch2_p99": float(np.percentile(ch2f[M], 99.0)),
            "mm_std_pre": float("nan"), "mm_std_post": float("nan")}
    if quads is not None and len(quads) >= 2:
        pre, post = _module_medians([g, R], M, list(quads))
        if len(pre) >= 2:
            info["mm_std_pre"], info["mm_std_post"] = float(np.std(pre)), float(np.std(post))
    return out, info


# ----------------------------------------------------------------------------- AGC simulation
def _in_mask_fracs(v: np.ndarray, suffix: str = "") -> dict:
    return {f"frac{t}{suffix}": float((v >= t).mean()) if v.size else 0.0 for t in (240, 245, 250)}


def agc_gain(gray: np.ndarray, mask: np.ndarray, iqr_target: float, clip_frac: float, lo_ratio: float,
             params: dict | None = None, median_target: float | None = None) -> tuple:
    """Deterministic tone curve of the pseudo-colour camera -> (out uint8 HxW with background 0, info).

    With v = g[M], p = median, x_lo = quantile(v, lo_knee_q), iqr = max(q75 - q25, 2):
      a. contrast gain k = clip(iqr_target / iqr, 1, k_max) about the median, which is moved to `median_target`
         (None: kept); below x_lo the slope is k_lo = k * lo_ratio (the real camera compresses the cold tail);
      b. saturation knee: above the knee_q quantile the curve is rescaled by k2 in [k2_min, k2_max] so that the top
         `clip_frac` of the in-mask pixels reaches sat_level (the IQR is untouched because knee_q >= 0.75);
      c. rounding, in-mask values clipped to [15, 255].
    info: k, k_lo, k2, iqr_target, clip_frac, iqr_pre, median_pre, median_target, frac240_pre/245_pre/250_pre."""
    q = agc_params(params)
    g8 = _as_gray(gray)
    M = _as_mask(mask, g8.shape)
    out = np.zeros_like(g8)
    info = {"k": 1.0, "k_lo": 1.0, "k2": 1.0, "iqr_target": float(iqr_target), "clip_frac": float(clip_frac),
            "iqr_pre": float("nan"), "median_pre": float("nan"),
            "median_target": float("nan") if median_target is None else float(median_target),
            "frac240_pre": 0.0, "frac245_pre": 0.0, "frac250_pre": 0.0}
    if not M.any():
        return out, info
    lo_q = float(q.get("lo_knee_q", 0.25))
    knee_q = float(q["knee_q"])
    if not (0.0 <= lo_q <= 0.25 and 0.75 <= knee_q < 1.0):
        raise ValueError(f"stage1.agc: lo_knee_q must be in [0, 0.25] and knee_q in [0.75, 1) so that the IQR is set "
                         f"by the contrast gain alone (got lo_knee_q={lo_q}, knee_q={knee_q})")
    g = g8.astype(np.float32)
    v = g[M]
    x_lo, p25, p, p75 = (float(x) for x in np.percentile(v, [100.0 * lo_q, 25.0, 50.0, 75.0]))
    iqr = max(p75 - p25, 2.0)
    k = float(np.clip(float(iqr_target) / iqr, 1.0, float(q["k_max"])))
    k_lo = k * float(lo_ratio)
    p_out = p if median_target is None else float(median_target)
    res = np.where(g >= x_lo, p_out + k * (g - p), p_out + k * (x_lo - p) + k_lo * (g - x_lo)).astype(np.float32)
    ov = res[M]
    sat = float(q["sat_level"])
    f = float(np.clip(clip_frac, 0.0, 1.0 - knee_q))
    k2 = 1.0
    if f > 0:
        top, q_k = (float(x) for x in np.quantile(ov, [1.0 - f, knee_q]))
        if q_k < sat:
            k2 = float(np.clip((sat - q_k) / max(top - q_k, 1.0), float(q.get("k2_min", 1.0)), float(q["k2_max"])))
            if k2 != 1.0:
                res = np.where(res > q_k, q_k + k2 * (res - q_k), res)
    out[M] = np.clip(np.rint(res[M]), P.BLACK_THR + 1, 255).astype(np.uint8)
    info.update({"k": k, "k_lo": k_lo, "k2": k2, "iqr_pre": iqr, "median_pre": p})
    info.update(_in_mask_fracs(out[M], "_pre"))
    return out, info


def agc_sim(gray: np.ndarray, mask: np.ndarray, rng: np.random.Generator, params: dict | None = None,
            p_clip: float = 1.0, p_ironbow: float | None = None) -> tuple:
    """-> (gray_rt uint8 HxW, rgb uint8 HxWx3 (the pseudo-colour JPEG, decoded), info). params = cfg.stage1.agc.

    1. with prob p_clip the AGC tone curve agc_gain(iqr_target ~ U, clip_frac ~ U, lo_ratio ~ U, median_target ~ U),
       else the gray is kept; 2. palette (ironbow with prob p_ironbow, else uniform over the other palettes), black
    background, JPEG round trip with quality ~ U{jpeg_quality}; 3. v1 `preproc.ir_to_gray` inversion (the exact
    test-time path; if it rejects the palette - JPEG chroma error above v1's palette_max_err on tiny-foreground
    images - the KNOWN palette is inverted instead and pal_method is "forced_*"), background 0. The random draws are made in a fixed order whatever the branches taken, so a
    given rng state always yields the same copy.
    info: k, k_lo, k2, iqr_target, iqr_pre, iqr_post, clip_frac, palette, quality, frac240_pre, frac240, frac245,
    frac250, pal_err (+ clipped, median_pre, median_target, pal_found, pal_method)."""
    q = agc_params(params)
    g8 = _as_gray(gray)
    M = _as_mask(mask, g8.shape)
    u_clip = float(rng.random())
    t_iqr = float(rng.uniform(*q["iqr_target"]))
    lo_ratio = float(rng.uniform(*q["lo_gain_ratio"]))
    f = float(rng.uniform(*q["clip_frac"]))
    mt = q.get("median_target")
    t_med = float(rng.uniform(*mt)) if mt else None
    u_pal = float(rng.random())
    i_pal = int(rng.integers(1 << 30))
    quality = int(rng.integers(int(q["jpeg_quality"][0]), int(q["jpeg_quality"][1]) + 1))
    clipped = bool(p_clip > 0 and u_clip < p_clip)
    if clipped:
        out, info = agc_gain(g8, M, t_iqr, f, lo_ratio, q, median_target=t_med)
    else:
        out = np.where(M, np.maximum(g8, P.BLACK_THR + 1), 0).astype(np.uint8)
        v = out[M].astype(np.float32)
        iqr = float(max(np.subtract(*np.percentile(v, [75, 25])), 2.0)) if v.size else float("nan")
        info = {"k": 1.0, "k_lo": 1.0, "k2": 1.0, "iqr_target": float("nan"), "clip_frac": 0.0, "iqr_pre": iqr,
                "median_pre": float(np.median(v)) if v.size else float("nan"), "median_target": float("nan")}
        info.update(_in_mask_fracs(out[M], "_pre"))
    names = tuple(q.get("palettes") or P.AUG_PALETTES)
    p_iron = float(q["p_ironbow"] if p_ironbow is None else p_ironbow)
    if "ironbow" in names and (len(names) == 1 or u_pal < p_iron):
        name = "ironbow"
    else:
        others = [n for n in names if n != "ironbow"] or list(names)
        name = others[i_pal % len(others)]
    rgb = P.palette_lut(name)[out]
    rgb[~M] = 0
    rgb = P._jpeg_roundtrip(rgb, quality)
    gray_rt, pinfo = P.ir_to_gray(rgb, mask=M)
    method = str(pinfo.get("method"))
    if method == "bt601_fallback" and M.any():
        # tiny-foreground images at high gain: the JPEG chroma error exceeds v1's palette_max_err and ir_to_gray
        # falls back to luma, which is not a thermal gray at all. The palette is known here: invert through it.
        idx, m2, _ = P._invert_palette(rgb, M, name)
        gray_rt = np.zeros(M.shape, np.uint8)
        gray_rt[M] = np.maximum(np.clip(np.rint(idx[M]), 0, 255), P.BLACK_THR + 1).astype(np.uint8)
        method = f"forced_{m2}"
    gray_rt[~M] = 0
    v = gray_rt[M].astype(np.float32)
    info["iqr_post"] = float(np.subtract(*np.percentile(v, [75, 25]))) if v.size else float("nan")
    info.update(_in_mask_fracs(gray_rt[M]))
    info.update({"palette": name, "quality": quality, "pal_err": float(pinfo.get("err", 0.0)),
                 "pal_found": str(pinfo.get("palette")), "pal_method": method, "clipped": clipped})
    return gray_rt, rgb, info


def eval_copy_rng(stem: str) -> np.random.Generator:
    """rng of THE eval AGC copy of a train stem: default_rng([cfg.seed, int(stem[-4:]), eval_copy.seed_tag])."""
    tail = stem[-4:]
    if not tail.isdigit():
        raise ValueError(f"eval AGC copies exist for train stems named *NNNN only, got {stem!r}")
    c = V.cfg()
    return np.random.default_rng([int(c["seed"]), int(tail), int(c["stage1"]["agc"]["eval_copy"]["seed_tag"])])


def eval_copy(stem: str, gray: np.ndarray, mask: np.ndarray, params: dict | None = None) -> tuple:
    """The deterministic AGC copy (view "agc") of a train IR image -> agc_sim(...) with the eval_copy settings."""
    q = agc_params(params)
    ec = q["eval_copy"]
    return agc_sim(gray, mask, eval_copy_rng(stem), q, p_clip=float(ec["p_clip"]), p_ironbow=float(ec["p_ironbow"]))
