# -*- coding: utf-8 -*-
"""plan_v1 Stage-1 preprocessing library (PLAN.md strategy 1) — numpy / cv2 / scipy only, no torch.

Imported by stage1 (offline cache), stage2 (detector augmentation) and stage3 (crop classifier
augmentation).  Every public function is pure (no file IO, no global state other than lazily built,
read-only palette tables) and safe to call from DataLoader worker processes.

Public API
----------
Masks
  clean_mask(raw_bool, params=None) -> bool HxW
      raw fg (max(R,G,B) > 14) -> optional opening, drop specks < mask_min_area, fill enclosed holes
      < mask_fill_holes px.  Keeps the "non-black == GT union" property (EO IoU 1.0).
  fg_mask(rgb, thr=14, params=None) -> bool HxW          = clean_mask(rgb.max(2) > thr)

EO (visible)
  soft_knee(x, knee, ratio, width) -> same shape float   C1-continuous highlight compressor on [0,1]
  eo_glare_norm(rgb, mask, params=None, return_info=False) -> uint8 HxWx3 [, info]
      Mask-aware glare suppression: LAB, in-mask statistics only, soft-knee roll-off of L above an
      adaptive knee, bounded CLAHE on L (background filled with the in-mask median so the black canvas
      never drives the equaliser), ceiling so CLAHE cannot re-create specular peaks, background == 0.

IR (thermal)
  palette_names() -> tuple of base palette names usable for inversion / augmentation
  palette_lut(name) -> uint8 (256,3)          oriented so index 0 = cold, 255 = hot (bright end hot);
                                              "<name>_r" gives the reversed table.
  ir_to_gray(rgb, mask=None, params=None) -> (gray uint8 HxW, info dict)
      Gray-scale detection; pseudo-colour images are inverted through the best-fitting palette
      (lowest median nearest-colour distance on in-mask pixels; KD-tree).  For luma-monotone palettes
      the index is a precision-weighted fusion of the full-resolution luma inverse and the nearest
      colour index (JPEG keeps luma at full resolution but subsamples chroma, so tiny hotspots
      survive in luma).  Falls back to BT.601 luma when no palette fits (err >= palette_max_err).
  ir_thermal3(gray, mask, params=None) -> uint8 HxWx3
      [gray, 128 + rise_scale*(I-median)/IQR, |grad G_sigma * I| / p99]  (in-mask stats), bg == 0.

Augmentation (stage 2 / 3; rng = np.random.Generator)
  synth_glare(rgb, mask, rng, n_spots=None, return_alpha=False) -> uint8 HxWx3 [, alpha float32 HxW]
      1-3 random elliptical blobs / sun-glint streaks, super-Gaussian near-saturated core + soft halo,
      only inside the mask.
  agc_clip(gray, mask, frac, k_max=1.8) -> uint8 HxW
      capped linear gain about the median so ~top `frac` of in-mask pixels saturate (pseudo-colour
      test IR are AGC-stretched + clipped).
  random_colormap(gray, rng, mask=None, palettes=None, quality=(60, 95), p_ironbow=0.5, p_clip=0.5,
                  clip_frac=(0.02, 0.10)) -> uint8 HxWx3
      [optional AGC clip] + random thermal palette (ironbow-weighted, AUG_PALETTES = all but jet)
      + JPEG round trip at a random quality.
  colormap_roundtrip(gray, mask, rng, **kw) -> uint8 HxW
      ir_to_gray(random_colormap(gray)) with the background re-zeroed: the test-time IR path.

Config: every tunable is read from configs/v1.yaml `stage1:` via common.cfg() with the defaults in
_DEFAULTS below (new keys not in v1.yaml: mask_fill_holes, eo_glare.knee_quantile, eo_glare.knee_max,
eo_glare.knee_width, ir_thermal.iqr_min).  Any function also accepts an explicit `params` dict
(same layout as the yaml `stage1` section) which overrides the config.
"""
from __future__ import annotations

import functools

import cv2
import numpy as np

BLACK_THR = 14

# ----------------------------------------------------------------------------- parameters
_DEFAULTS = {
    "black_thr": 14,
    "mask_open": 0,          # px kernel of morphological opening (0 = off)
    "mask_min_area": 20,     # drop fg components smaller than this
    "mask_fill_holes": 0,    # fill enclosed bg holes smaller than this (0 = off: measured on all train
                             # EO it lowers IoU vs GT union 0.999999 -> 0.999895, enclosed inter-module gaps)
    "eo_glare": {
        "knee": 0.80,            # minimum knee (L in 0..1)
        "knee_quantile": 0.85,   # adaptive knee = in-mask L quantile, clipped to [knee, knee_max]
        "knee_max": 0.95,
        "knee_width": 0.08,      # width of the quadratic soft-knee transition
        "ratio": 0.35,           # slope above the knee
        "clahe_clip": 1.6,
        "clahe_tiles": 8,
        "clahe_blend": 0.5,
    },
    "ir_thermal": {
        "color_thr": 2.0,        # mean |R-G|+|G-B| (in-mask) above which the image is pseudo-colour
        "palette_max_err": 18.0, # accept palette inversion only if median NN colour distance < this
        "rise_scale": 24.0,
        "grad_sigma": 1.0,
        "iqr_min": 2.0,          # floor for the in-mask IQR (flat images)
    },
}


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


@functools.lru_cache(maxsize=1)
def _cfg_stage1() -> dict:
    try:
        import common
        return _merge(_DEFAULTS, common.cfg().get("stage1", {}) or {})
    except Exception:          # library usable stand-alone (no yaml / no common on path)
        return _merge(_DEFAULTS, {})


def stage1_params(params: dict | None = None) -> dict:
    """Effective stage1 parameters (defaults <- configs/v1.yaml <- explicit `params`)."""
    return _merge(_cfg_stage1(), params or {})


# ----------------------------------------------------------------------------- masks
def clean_mask(raw: np.ndarray, params: dict | None = None) -> np.ndarray:
    """Clean a raw non-black foreground mask (bool HxW).

    1. optional morphological opening (`mask_open` px, 0 = off; the EO canvas is exactly GT so off),
    2. remove 8-connected fg components with area < `mask_min_area` (JPEG specks on the black canvas),
    3. fill 4-connected bg holes that do not touch the border with area < `mask_fill_holes`
       (dark cells / cold pixels <= 14 inside a module, which belong to the GT polygon).
    """
    p = stage1_params(params)
    m = np.ascontiguousarray(raw, dtype=bool)
    k = int(p.get("mask_open", 0) or 0)
    if k > 0:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, ker).astype(bool)
    min_area = int(p.get("mask_min_area", 0) or 0)
    if min_area > 0 and m.any():
        n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        small = np.zeros(n, dtype=bool)
        small[1:] = st[1:, cv2.CC_STAT_AREA] < min_area
        if small.any():
            m = m & ~small[lab]
    hole_area = int(p.get("mask_fill_holes", 0) or 0)
    if hole_area > 0 and m.any() and not m.all():
        inv = (~m).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
        H, W = m.shape
        x0, y0 = st[:, cv2.CC_STAT_LEFT], st[:, cv2.CC_STAT_TOP]
        x1, y1 = x0 + st[:, cv2.CC_STAT_WIDTH], y0 + st[:, cv2.CC_STAT_HEIGHT]
        inner = (x0 > 0) & (y0 > 0) & (x1 < W) & (y1 < H)
        fill = inner & (st[:, cv2.CC_STAT_AREA] < hole_area)
        fill[0] = False
        if fill.any():
            m = m | fill[lab]
    return m


def fg_mask(rgb: np.ndarray, thr: int | None = None, params: dict | None = None) -> np.ndarray:
    """Cleaned non-black foreground of an RGB/gray uint8 image."""
    p = stage1_params(params)
    thr = int(p.get("black_thr", BLACK_THR) if thr is None else thr)
    raw = (rgb.max(axis=2) if rgb.ndim == 3 else rgb) > thr
    return clean_mask(raw, p)


def _keep_fg(out: np.ndarray, ref: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Guarantee in-mask pixels stay non-black (max > BLACK_THR) after a transform so that
    fg_mask(out) == mask: offending pixels fall back to the reference (source) pixel."""
    mx = out.max(axis=2) if out.ndim == 3 else out
    bad = mask & (mx <= BLACK_THR)
    if bad.any():
        out[bad] = ref[bad]
    return out


# ----------------------------------------------------------------------------- EO glare suppression
def soft_knee(x: np.ndarray, knee: float, ratio: float, width: float = 0.08) -> np.ndarray:
    """Soft-knee highlight compressor on values in [0,1] (audio-compressor style, C1 continuous):
        x <= knee - w/2           : y = x                      (mid-tones untouched)
        |x - knee| <  w/2         : y = x + (ratio-1)(x-knee+w/2)^2 / (2w)
        x >= knee + w/2           : y = knee + ratio (x - knee)
    """
    x = np.asarray(x, dtype=np.float32)
    w = max(float(width), 1e-6)
    lo, hi = knee - w / 2.0, knee + w / 2.0
    y = x.copy()
    mid = (x > lo) & (x < hi)
    y[mid] = x[mid] + (ratio - 1.0) * (x[mid] - lo) ** 2 / (2.0 * w)
    top = x >= hi
    y[top] = knee + ratio * (x[top] - knee)
    return y


def eo_glare_norm(rgb: np.ndarray, mask: np.ndarray, params: dict | None = None,
                  return_info: bool = False):
    """Mask-aware glare suppression for an EO RGB uint8 image (PLAN strategy 1).

    * statistics (knee quantile, CLAHE fill value) are computed ONLY on in-mask pixels;
    * L (LAB, 0..1) is compressed above an adaptive knee: knee_eff = clip(Q_q(L|mask), knee, knee_max)
      -> bright-panel groups (G01/G02/G03, median L ~0.8) keep their body untouched and only the top
      tail (specular peaks) is rolled off; dark-panel groups get the fixed `knee`;
    * bounded CLAHE on the compressed L with the background filled by the in-mask median (the black
      canvas would otherwise dominate tile histograms), blended with `clahe_blend` and capped at the
      soft-knee ceiling knee + ratio*(1-knee) so equalisation cannot rebuild the peaks;
    * a/b chroma untouched; background forced to exactly 0; in-mask pixels kept non-black.
    """
    p = stage1_params(params)["eo_glare"]
    mask = np.asarray(mask, dtype=bool)
    out = np.zeros_like(rgb)
    if not mask.any():
        return (out, {"knee_eff": None}) if return_info else out
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    L = lab[..., 0].astype(np.float32) / 255.0
    Lm = L[mask]
    knee_eff = float(np.clip(np.quantile(Lm, float(p["knee_quantile"])), p["knee"], p["knee_max"]))
    ratio = float(p["ratio"])
    Lc = soft_knee(L, knee_eff, ratio, float(p["knee_width"]))
    ceiling = knee_eff + ratio * (1.0 - knee_eff)

    blend = float(p["clahe_blend"])
    if blend > 0:
        L8 = np.clip(np.rint(Lc * 255.0), 0, 255).astype(np.uint8)
        L8[~mask] = np.uint8(np.median(L8[mask]))
        t = int(p["clahe_tiles"])
        clahe = cv2.createCLAHE(clipLimit=float(p["clahe_clip"]), tileGridSize=(t, t))
        Le = clahe.apply(L8).astype(np.float32) / 255.0
        Lo = (1.0 - blend) * Lc + blend * Le
        Lo = np.minimum(Lo, max(ceiling, float(Lc[mask].max())))
    else:
        Lo = Lc
    lab[..., 0] = np.clip(np.rint(Lo * 255.0), 0, 255).astype(np.uint8)
    res = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    out[mask] = res[mask]
    out = _keep_fg(out, rgb, mask)
    if return_info:
        return out, {"knee_eff": knee_eff, "ceiling": ceiling,
                     "glare_frac_before": float((Lm > 0.94).mean()),
                     "glare_frac_after": float((Lo[mask] > 0.94).mean())}
    return out


# ----------------------------------------------------------------------------- thermal palettes
# 'ironbow' approximation: black -> indigo -> purple -> magenta -> red -> orange -> yellow -> white.
# Low end follows the classic FLIR iron palette; from purple (149,8,154) upward the control points
# were read off the colour trajectory of the 200 pseudo-colour test IR images (sum-quantile medians
# and a robust principal-curve fit of 600k eroded in-mask pixels, stage-1 exploration).  Positions
# along the LUT are proportional to RGB arc length.  Luma is strictly increasing -> dark = cold.
_IRONBOW_CP = np.array([
    (0, 0, 0), (0, 0, 40), (10, 0, 90), (40, 0, 128), (80, 0, 148), (115, 2, 156),
    (149, 8, 154), (172, 17, 152), (190, 29, 138), (205, 42, 121), (218, 56, 103), (226, 67, 84),
    (235, 82, 63), (242, 96, 46), (247, 109, 33), (251, 121, 24), (252, 132, 16), (252, 146, 9),
    (252, 160, 5), (252, 175, 4), (252, 191, 8), (253, 206, 20), (252, 218, 40), (253, 229, 66),
    (252, 238, 99), (251, 245, 140), (249, 248, 164), (248, 251, 187), (246, 252, 210),
    (245, 253, 234), (248, 254, 248)], dtype=np.float64)

_MPL_PALETTES = ("inferno", "magma", "plasma", "hot", "afmhot", "gist_heat", "turbo", "jet", "rainbow")
_PALETTES = ("ironbow",) + _MPL_PALETTES
_LUMA_W = np.array([0.299, 0.587, 0.114], dtype=np.float64)
# JPEG error model used to fuse the two palette-index estimates (in 0..255 units):
_SIGMA_LUMA = 1.5     # luma is stored at full resolution, mild quantisation
_SIGMA_CHROMA = 6.0   # chroma is 2x2-subsampled + coarser quantised (median NN error ~7 on test IR)


# Palettes used by default for round-trip augmentation.  'jet' is excluded: when an image only spans
# jet's yellow->red half, 'hot' fits the colours equally well with the opposite heat direction, and the
# measured round trip on 40 train IR images x 3 JPEG qualities reversed some images (corr down to -0.96,
# MAE 6.1 vs <= 2.1 for every other palette).
AUG_PALETTES = tuple(n for n in _PALETTES if n != "jet")


def palette_names() -> tuple:
    return _PALETTES


def _arc_resample(cp: np.ndarray, n: int = 256) -> np.ndarray:
    seg = np.linalg.norm(np.diff(cp, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    u = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(u, s, cp[:, c]) for c in range(3)], axis=1)


@functools.lru_cache(maxsize=None)
def _palette_float(name: str) -> np.ndarray:
    """(256,3) float64 RGB 0..255 for a palette name ("<name>_r" = reversed), oriented hot = bright end."""
    rev = name.endswith("_r")
    base = name[:-2] if rev else name
    if base == "ironbow":
        lut = _arc_resample(_IRONBOW_CP, 256)
    elif base in _MPL_PALETTES:
        from matplotlib import colormaps
        lut = colormaps[base](np.linspace(0.0, 1.0, 256))[:, :3] * 255.0
    else:
        raise KeyError(f"unknown palette {name!r}")
    if lut[-1] @ _LUMA_W < lut[0] @ _LUMA_W:     # thermal convention: the bright end is hot
        lut = lut[::-1]
    return np.ascontiguousarray(lut[::-1] if rev else lut)


def palette_lut(name: str) -> np.ndarray:
    """uint8 (256,3) RGB look-up table: gray index -> colour."""
    return np.clip(np.rint(_palette_float(name)), 0, 255).astype(np.uint8)


@functools.lru_cache(maxsize=None)
def _palette_tree(name: str):
    from scipy.spatial import cKDTree
    return cKDTree(_palette_float(name))


@functools.lru_cache(maxsize=None)
def _palette_luma(name: str):
    """(luma per index, is_strictly_monotone, |d luma/d idx|, |d rgb/d idx|) for index fusion."""
    lut = _palette_float(name)
    y = lut @ _LUMA_W
    dy = np.gradient(y)
    mono = bool(np.all(np.diff(y) > 0.02))
    drgb = np.linalg.norm(np.gradient(lut, axis=0), axis=1)
    return y, mono, np.abs(dy), drgb


def _color_score(rgb: np.ndarray, mask: np.ndarray) -> float:
    px = rgb[mask].astype(np.int16)
    if len(px) == 0:
        return 0.0
    return float((np.abs(px[:, 0] - px[:, 1]) + np.abs(px[:, 1] - px[:, 2])).mean())


def _subsample(px: np.ndarray, n: int) -> np.ndarray:
    if len(px) <= n:
        return px
    step = len(px) / n                      # deterministic stride (pure function)
    return px[(np.arange(n) * step).astype(np.int64)]


def rank_palettes(px: np.ndarray, names=None, n_sample: int = 20000) -> list:
    """[(median NN distance, p90, name)] sorted ascending, for an (N,3) array of in-mask RGB pixels.
    Palettes and their reverses share the same colour set (identical distance); the orientation is
    fixed by the hot = bright convention in _palette_float, so only base names are ranked."""
    sub = _subsample(px.astype(np.float64), n_sample)
    out = []
    for nm in (names or _PALETTES):
        d, _ = _palette_tree(nm).query(sub, k=1)
        out.append((float(np.median(d)), float(np.percentile(d, 90)), nm))
    return sorted(out)


def _invert_palette(rgb: np.ndarray, mask: np.ndarray, name: str):
    """Palette index (float 0..255) for every in-mask pixel; returns (idx HxW float32, method)."""
    px = rgb[mask].astype(np.float64)
    d_nn, i_nn = _palette_tree(name).query(px, k=1)
    i_nn = i_nn.astype(np.float64)
    ylut, mono, dy, drgb = _palette_luma(name)
    if mono:
        yv = px @ _LUMA_W
        i_y = np.interp(yv, ylut, np.arange(256, dtype=np.float64))
        var_y = (_SIGMA_LUMA / np.maximum(dy[np.clip(np.rint(i_y).astype(int), 0, 255)], 1e-3)) ** 2
        var_c = (_SIGMA_CHROMA / np.maximum(drgb[i_nn.astype(int)], 1e-3)) ** 2
        fused = (i_y / var_y + i_nn / var_c) / (1.0 / var_y + 1.0 / var_c)
        # chroma bleeding at sharp colour edges can snap the NN index to a far palette segment:
        # trust only the full-resolution luma estimate there.
        ok = np.abs(i_nn - i_y) <= 3.0 * np.sqrt(var_y + var_c)
        val, method = np.where(ok, fused, i_y), "palette_fused"
    else:
        val, method = i_nn, "palette_nearest"
    idx = np.zeros(mask.shape, np.float32)
    idx[mask] = val
    return idx, method, d_nn


def ir_to_gray(rgb: np.ndarray, mask: np.ndarray | None = None, params: dict | None = None):
    """IR image (gray or pseudo-colour RGB uint8) -> (gray uint8 HxW, info).

    gray images (mean |R-G|+|G-B| <= color_thr on in-mask pixels): BT.601 luma (== R == G == B).
    pseudo-colour: rank candidate palettes by median nearest-colour distance on in-mask pixels; if the
    best one is < palette_max_err the image is inverted through it (dark = cold, bright = hot by
    construction), else BT.601 luma fallback.  Background is 0; in-mask pixels are kept > 14 so the
    cached gray reproduces the same fg mask.
    """
    p = stage1_params(params)
    q = p["ir_thermal"]
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[..., None], 3, axis=2)
    if mask is None:
        mask = fg_mask(rgb, params=p)
    mask = np.asarray(mask, dtype=bool)
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    score = _color_score(rgb, mask)
    info = {"pseudo": bool(score > float(q["color_thr"])), "color_score": round(score, 3)}
    gray = np.zeros(mask.shape, np.uint8)
    if not mask.any():
        info.update(method="empty", palette="gray", err=0.0)
        return gray, info
    if not info["pseudo"]:
        gray[mask] = luma[mask]
        info.update(method="gray", palette="gray", err=0.0)
    else:
        ranked = rank_palettes(rgb[mask])
        err, err90, best = ranked[0]
        info.update(err=round(err, 3), err_p90=round(err90, 3),
                    second=ranked[1][2], second_err=round(ranked[1][0], 3))
        if err < float(q["palette_max_err"]):
            idx, method, _ = _invert_palette(rgb, mask, best)
            gray[mask] = np.clip(np.rint(idx[mask]), 0, 255).astype(np.uint8)
            info.update(method=method, palette=best)
        else:
            gray[mask] = luma[mask]
            info.update(method="bt601_fallback", palette="none")
    gray[mask] = np.maximum(gray[mask], BLACK_THR + 1)
    return gray, info


# ----------------------------------------------------------------------------- IR thermal 3-channel
def ir_thermal3(gray: np.ndarray, mask: np.ndarray, params: dict | None = None) -> np.ndarray:
    """3-channel thermal map uint8 HxWx3, background 0 in every channel:
       ch0 gray intensity;
       ch1 relative rise vs this image's in-mask median, robustly scaled: 128 + rise_scale*(I-med)/IQR;
       ch2 local thermal gradient |Sobel(G_sigma * I)| / in-mask p99 (bg filled with the median first
           so module-vs-canvas edges do not dominate the normaliser).
    """
    q = stage1_params(params)["ir_thermal"]
    mask = np.asarray(mask, dtype=bool)
    out = np.zeros(gray.shape + (3,), np.uint8)
    if not mask.any():
        return out
    I = gray.astype(np.float32)
    v = I[mask]
    p25, med, p75 = np.percentile(v, [25, 50, 75])
    iqr = max(float(p75 - p25), float(q["iqr_min"]))
    rise = 128.0 + float(q["rise_scale"]) * (I - med) / iqr
    F = I.copy()
    F[~mask] = med
    s = float(q["grad_sigma"])
    if s > 0:
        F = cv2.GaussianBlur(F, (0, 0), s)
    gx = cv2.Sobel(F, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(F, cv2.CV_32F, 0, 1, ksize=3)
    g = np.sqrt(gx * gx + gy * gy)
    p99 = max(float(np.percentile(g[mask], 99)), 1e-3)
    out[..., 0][mask] = gray[mask]
    out[..., 1][mask] = np.clip(np.rint(rise[mask]), 0, 255).astype(np.uint8)
    out[..., 2][mask] = np.clip(np.rint(255.0 * g[mask] / p99), 0, 255).astype(np.uint8)
    return out


# ----------------------------------------------------------------------------- augmentation
def _jpeg_roundtrip(rgb: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def synth_glare(rgb: np.ndarray, mask: np.ndarray, rng: np.random.Generator,
                n_spots: int | None = None, return_alpha: bool = False):
    """Paint 1-3 synthetic specular highlights on EO panels (inside `mask` only).

    Each spot is either a roundish blob (sun reflection) or a thin elongated streak (glint along the
    frame/glass), with a super-Gaussian near-saturated core exp(-r^p), p in [1.6, 3] (flat-topped
    plateau like a clipped sensor) plus a wide low-amplitude halo (lens bloom).  Size scales with
    sqrt(mask area) so it is consistent for 90-tile arrays and single large modules.  Colour is
    near-white with a slight cool/warm tint.  Alpha composites toward that colour; background stays 0.
    """
    mask = np.asarray(mask, dtype=bool)
    H, W = mask.shape
    out = rgb.astype(np.float32)
    alpha_tot = np.zeros((H, W), np.float32)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return (rgb.copy(), alpha_tot) if return_alpha else rgb.copy()
    S = float(np.sqrt(len(ys)))
    n = int(n_spots) if n_spots is not None else int(rng.integers(1, 4))
    keep = np.ones((H, W), np.float32)            # running product of (1 - alpha_i)
    for _ in range(n):
        j = int(rng.integers(len(ys)))
        cy, cx = float(ys[j]), float(xs[j])
        if rng.random() < 0.6:                      # blob
            a = S * rng.uniform(0.03, 0.12)
            b = a * rng.uniform(0.5, 1.0)
        else:                                       # streak
            a = S * rng.uniform(0.12, 0.45)
            b = a * rng.uniform(0.04, 0.12)
        th = rng.uniform(0.0, np.pi)
        pw = rng.uniform(1.6, 3.0)
        amp = rng.uniform(0.75, 1.0)
        halo_s = rng.uniform(1.8, 3.2)
        halo_a = rng.uniform(0.08, 0.3)
        R = int(np.ceil(max(a, b) * halo_s * 2.2)) + 2
        y0, y1 = max(0, int(cy) - R), min(H, int(cy) + R + 1)
        x0, x1 = max(0, int(cx) - R), min(W, int(cx) + R + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx, dy = xx - cx, yy - cy
        c, s = np.cos(th), np.sin(th)
        u = (dx * c + dy * s) / a
        v = (-dx * s + dy * c) / b
        r2 = u * u + v * v
        al = amp * np.exp(-np.power(r2, pw / 2.0)) + halo_a * np.exp(-r2 / (halo_s ** 2))
        keep[y0:y1, x0:x1] *= 1.0 - np.clip(al, 0.0, 1.0)
    alpha_tot = (1.0 - keep) * mask
    tint = np.array([255.0, 255.0, 255.0]) * rng.uniform(0.96, 1.0) + rng.uniform(-8, 8, size=3)
    tint = np.clip(tint, 225, 255).astype(np.float32)
    out = out + alpha_tot[..., None] * (tint[None, None, :] - out)
    res = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    res[~mask] = 0
    return (res, alpha_tot.astype(np.float32)) if return_alpha else res


def agc_clip(gray: np.ndarray, mask: np.ndarray, frac: float, k_max: float = 1.8) -> np.ndarray:
    """Simulate the pseudo-colour test IR dynamic range: linear gain k about the in-mask median, chosen
    so the top `frac` of in-mask pixels saturate at 255, capped at k_max (in-mask values stay >= 15).
    Calibration (median over images of in-mask quantiles p1/p5/p25/p50/p75/p95/p99):
        train gray   59 101 146 166 186 208 215   (IQR 35)
        test pseudo  74  91 134 165 193 241 252   (IQR 57, 5.3 % of pixels at the palette's white end)
    i.e. a gain of ~1.5-1.8 with top clipping; an uncapped gain over-stretches flat images."""
    mask = np.asarray(mask, dtype=bool)
    if frac <= 0 or not mask.any():
        return gray
    v = gray[mask].astype(np.float32)
    med, top = float(np.median(v)), float(np.quantile(v, 1.0 - frac))
    if top >= 255 or med >= 254:
        return gray
    k = float(np.clip((255.0 - med) / max(top - med, 1.0), 1.0, k_max))
    out = med + (gray.astype(np.float32) - med) * k
    res = np.zeros_like(gray)
    res[mask] = np.clip(np.rint(out[mask]), BLACK_THR + 1, 255).astype(np.uint8)
    return res


def random_colormap(gray: np.ndarray, rng: np.random.Generator, mask: np.ndarray | None = None,
                    palettes=None, quality=(60, 95), p_ironbow: float = 0.5,
                    p_clip: float = 0.5, clip_frac=(0.02, 0.10)) -> np.ndarray:
    """Render a gray IR image with a random thermal palette (ironbow with prob p_ironbow, else uniform
    over the others; default set AUG_PALETTES), black background, then JPEG round trip with quality
    ~ U[quality].  With prob p_clip the highlights are first AGC-clipped (agc_clip, frac ~ U[clip_frac])
    like the pseudo-colour test images."""
    if mask is None:
        mask = gray > BLACK_THR
    mask = np.asarray(mask, dtype=bool)
    names = tuple(palettes) if palettes else AUG_PALETTES
    if "ironbow" in names and len(names) > 1 and rng.random() < p_ironbow:
        name = "ironbow"
    else:
        others = [n for n in names if n != "ironbow"] or list(names)
        name = others[int(rng.integers(len(others)))]
    if p_clip > 0 and rng.random() < p_clip:
        gray = agc_clip(gray, mask, float(rng.uniform(*clip_frac)))
    rgb = palette_lut(name)[gray]
    rgb[~mask] = 0
    q = int(rng.integers(int(quality[0]), int(quality[1]) + 1))
    return _jpeg_roundtrip(rgb, q)


def colormap_roundtrip(gray: np.ndarray, mask: np.ndarray, rng: np.random.Generator,
                       **kw) -> np.ndarray:
    """Colormap round-trip augmentation: gray -> random palette + JPEG -> ir_to_gray -> gray."""
    mask = np.asarray(mask, dtype=bool)
    rgb = random_colormap(gray, rng, mask=mask, **kw)
    g, _ = ir_to_gray(rgb, mask=mask)
    g[~mask] = 0
    return g
