# -*- coding: utf-8 -*-
"""Corner consensus and seam-gradient edge refinement of fused module quads (SCHEMAS_V2.md section 6.3, WP-D).

Pure numpy / shapely functions, no I/O except `load_params`:

    consensus(aligned, conf, src, branch, ref, p)  -> (quad, info)    robust per-corner fusion of a cluster
    edge_refine(quad, img_gray, p)                 -> (quad', shifts) sub-pixel edge shift on the image gradient
    corner_metrics(pred_quad, gt_quad)             -> {corner_px, corner_px_max, area_ratio, iou, r}
    load_params(mod)                               -> consensus params (study result or v2.yaml defaults)

Why not the v1 geometry: v1's fused quad is the conf-weighted online MEAN of every member's corners. One source
that merges a module with its neighbour or cuts a corner moves the mean by (its offset) / n; with 20-30 test
sources the mean is stable, but its bias is the mean bias of all detectors, outliers included. The consensus keeps,
per corner, the members within `trim_k` robust scales of the weighted median and averages those.
"""
from __future__ import annotations

import math

import numpy as np

import v2common as V

C = V.C

CORNER_KEYS = ("rep_per_source", "weight_pow", "arch_w", "trim_k", "trim_max_frac", "min_n_trim", "tau_floor_px",
               "tau_floor_rel", "min_iou_ref")
EDGE_KEYS = ("enable", "max_px", "step_px", "inner_px", "outer_px", "end_trim", "lambda_px", "min_gain",
             "min_side_px")
_EDGE_MIN_IOU = 0.8                                     # a refined quad below this IoU with its input is rejected


# ============================================================================ parameters
def default_params() -> dict:
    """cfg.stage2.corner (consensus keys only) + candidates.min_member_area."""
    s2 = V.cfg()["stage2"]
    missing = [k for k in CORNER_KEYS if k not in s2["corner"]]
    if missing:
        raise KeyError(f"v2.yaml: stage2.corner lacks {missing}")
    p = {k: s2["corner"][k] for k in CORNER_KEYS}
    p["arch_w"] = dict(p["arch_w"])
    p["min_member_area"] = float(s2["candidates"].get("min_member_area", 1.0))
    return p


def params_path(mod: str):
    return V.CKPT / "corner_refiner" / f"consensus_{mod}.json"


def decode_params(p: dict) -> dict:
    """JSON form -> python (trim_k may be stored as the string "inf")."""
    out = dict(p)
    out["trim_k"] = float(out["trim_k"])
    out["arch_w"] = {k: float(v) for k, v in dict(out["arch_w"]).items()}
    return out


def encode_params(p: dict) -> dict:
    """python -> strict-JSON form (inf is not valid JSON: stored as "inf")."""
    out = dict(p)
    out["trim_k"] = "inf" if math.isinf(float(p["trim_k"])) else float(p["trim_k"])
    out["arch_w"] = {k: float(v) for k, v in dict(p["arch_w"]).items()}
    return out


def load_params(mod: str) -> dict:
    """Consensus parameters of a modality: CKPT/corner_refiner/consensus_{MOD}.json["params"] (written by
    `s2v2_candidates.py --steps study`) completed with the v2.yaml defaults, or the defaults when no study ran."""
    if mod not in C.MODS:
        raise ValueError(f"mod must be one of {C.MODS}, got {mod!r}")
    p = default_params()
    path = params_path(mod)
    if path.exists():
        j = V.read_json(path)
        if "params" not in j:
            raise KeyError(f"{path}: no 'params' entry (corrupt study output; delete it and re-run "
                           f"`s2v2_candidates.py --round 2 --steps study`)")
        p.update(decode_params(V.deep_merge(encode_params(p), j["params"])))
    return p


def edge_params() -> dict:
    e = V.cfg()["stage2"]["edge_refine"]
    missing = [k for k in EDGE_KEYS if k not in e]
    if missing:
        raise KeyError(f"v2.yaml: stage2.edge_refine lacks {missing}")
    return {k: e[k] for k in EDGE_KEYS}


# ============================================================================ small geometry helpers
def _wmedian(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted median along axis 0 of x (n, ...) with weights w (n,). The midpoint of the two central values is
    returned when the cumulative weight hits exactly one half (so equal weights give np.median)."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    flat = x.reshape(n, -1)
    order = np.argsort(flat, axis=0, kind="stable")
    xs = np.take_along_axis(flat, order, axis=0)
    ws = np.asarray(w, dtype=np.float64)[order]
    cw = np.cumsum(ws, axis=0)
    half = 0.5 * cw[-1]
    tol = 1e-12 * np.maximum(cw[-1], 1.0)
    k = np.minimum((cw < half - tol).sum(axis=0), n - 1)             # first index with cw >= half
    cols = np.arange(flat.shape[1])
    lo = xs[k, cols]
    tie = (np.abs(cw[k, cols] - half) <= tol) & (k + 1 < n)
    hi = xs[np.minimum(k + 1, n - 1), cols]
    return np.where(tie, 0.5 * (lo + hi), lo).reshape(x.shape[1:])


def is_convex(q: np.ndarray) -> bool:
    """Strictly convex, non-degenerate 4-gon (consistent turn direction)."""
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (4, 2) or not np.isfinite(q).all():
        return False
    e = np.roll(q, -1, axis=0) - q
    cr = e[:, 0] * np.roll(e, -1, axis=0)[:, 1] - e[:, 1] * np.roll(e, -1, axis=0)[:, 0]
    return bool((cr > 1e-9).all() or (cr < -1e-9).all())


def valid_quad(q, min_area: float = 1.0) -> bool:
    return is_convex(q) and C.poly_area(q) >= min_area


def _align(q: np.ndarray, ref: np.ndarray) -> np.ndarray:
    d = [float(((np.roll(q, -s, axis=0) - ref) ** 2).sum()) for s in range(4)]
    return np.roll(q, -int(np.argmin(d)), axis=0)


# ============================================================================ consensus
def consensus(aligned: np.ndarray, conf: np.ndarray, src: np.ndarray, branch: np.ndarray, ref: np.ndarray,
              p: dict) -> tuple:
    """aligned (N,4,2) member quads already cyclically aligned to ref (v1 align_to), conf (N,), src (N,) int source
    id, branch (N,) str, ref (4,2) = v1 online fused quad. -> (quad (4,2) ordered with C.order_quad, info
    {n_src, n_trim, used_ref: bool, corner_mad_px}).

    n_src = members left after steps 1-2; n_trim = the largest number of members trimmed at one corner;
    corner_mad_px = mean over the corners of 1.4826 * weighted median distance to the corner median (before the
    floors). Algorithm: SCHEMAS_V2.md section 6.3."""
    ref = np.asarray(ref, dtype=np.float64).reshape(4, 2)
    A = np.asarray(aligned, dtype=np.float64).reshape(-1, 4, 2)
    conf = np.asarray(conf, dtype=np.float64).reshape(-1)
    src = np.asarray(src).reshape(-1)
    branch = np.asarray(branch).reshape(-1)
    if not (len(A) == len(conf) == len(src) == len(branch)):
        raise ValueError(f"consensus: inconsistent member arrays ({len(A)}, {len(conf)}, {len(src)}, {len(branch)})")
    info = {"n_src": 0, "n_trim": 0, "used_ref": True, "corner_mad_px": 0.0}
    ref_o = C.order_quad(ref)
    if len(A) == 0:
        return ref_o, info
    # 1. finite, non-degenerate members
    x, y = A[..., 0], A[..., 1]
    with np.errstate(invalid="ignore"):
        area = 0.5 * np.abs((x * np.roll(y, -1, axis=1) - y * np.roll(x, -1, axis=1)).sum(axis=1))
    ok = np.isfinite(A).all(axis=(1, 2)) & np.isfinite(conf) & (area >= float(p.get("min_member_area", 1.0)))
    idx = np.flatnonzero(ok)
    # 2. one representative per source (multi-label NMS emits the same quad once per class)
    if len(idx) and p.get("rep_per_source", True):
        o = idx[np.lexsort((idx, -conf[idx], src[idx]))]              # by source, then conf desc, then input order
        first = np.ones(len(o), bool)
        first[1:] = src[o][1:] != src[o][:-1]
        idx = np.sort(o[first])
    n = len(idx)
    info["n_src"] = int(n)
    if n == 0:
        return ref_o, info
    A, conf, branch = A[idx], conf[idx], branch[idx]
    # 3. weights
    aw = p.get("arch_w") or {}
    w = np.maximum(conf, 1e-6) ** float(p.get("weight_pow", 1.0)) * np.array([float(aw.get(str(b), 1.0)) for b in branch])
    if not np.isfinite(w).all() or w.sum() <= 0:
        raise ValueError(f"consensus: invalid member weights {w.tolist()} (conf {conf.tolist()}, arch_w {aw})")
    # 4. per-corner trimmed weighted mean
    med = _wmedian(A, w)                                              # (4, 2)
    d = np.linalg.norm(A - med[None], axis=2)                         # (n, 4)
    mad = 1.4826 * _wmedian(d, w)                                     # (4,)
    info["corner_mad_px"] = float(mad.mean())
    trim_k = float(p.get("trim_k", math.inf))
    keep = np.ones((n, 4), bool)
    if n >= int(p.get("min_n_trim", 3)) and math.isfinite(trim_k):
        tau = np.maximum(mad, max(float(p.get("tau_floor_rel", 0.0)) * math.sqrt(max(C.poly_area(ref), 0.0)),
                                  float(p.get("tau_floor_px", 0.0))))
        keep = d <= trim_k * tau[None]
        wsum, max_frac = float(w.sum()), float(p.get("trim_max_frac", 0.4))
        for j in range(4):
            dropped = np.flatnonzero(~keep[:, j])
            if not len(dropped):
                continue
            dropped = dropped[np.argsort(d[dropped, j], kind="stable")]   # nearest first
            dw = float(w[dropped].sum())
            for i in dropped:
                if dw / wsum <= max_frac + 1e-12:
                    break
                keep[i, j] = True
                dw -= float(w[i])
    info["n_trim"] = int((~keep).sum(axis=0).max())
    kw = keep * w[:, None]                                            # (n, 4)
    corners = (A * kw[:, :, None]).sum(axis=0) / kw.sum(axis=0)[:, None]
    # 5. validity + agreement with the reference
    Q = C.order_quad(corners)
    if valid_quad(Q, 1.0) and C.poly_iou(Q, ref_o) >= float(p.get("min_iou_ref", 0.0)):
        info["used_ref"] = False
        return Q, info
    return ref_o, info


# ============================================================================ edge refinement
def _bilinear(img: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Bilinear samples of a float32 HxW image at pts (..., 2) = (x, y); coordinates are clamped to the image."""
    H, W = img.shape
    x = np.clip(pts[..., 0], 0.0, W - 1.0)
    y = np.clip(pts[..., 1], 0.0, H - 1.0)
    x0 = np.minimum(np.floor(x).astype(np.int64), max(W - 2, 0))
    y0 = np.minimum(np.floor(y).astype(np.int64), max(H - 2, 0))
    x1, y1 = np.minimum(x0 + 1, W - 1), np.minimum(y0 + 1, H - 1)
    fx, fy = x - x0, y - y0
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x1] * fx * (1 - fy)
            + img[y1, x0] * (1 - fx) * fy + img[y1, x1] * fx * fy)


def _line_intersection(p1, d1, p2, d2):
    """Intersection of the lines p1 + s*d1 and p2 + t*d2 (None when they are parallel)."""
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-9:
        return None
    s = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / den
    return p1 + s * d1


def edge_refine(quad: np.ndarray, img_gray: np.ndarray, p: dict) -> tuple:
    """-> (quad', shifts (4,) px, positive = outward). shifts[i] belongs to the edge quad[i] -> quad[i + 1] of the
    INPUT; quad' is ordered with C.order_quad. Each edge of length >= min_side_px is moved along its outward normal
    to the position t in [-max_px, max_px] that maximises (inside minus outside brightness) - lambda_px * |t|, and
    only when that beats the unshifted edge by min_gain grey levels. A module is assumed brighter than the seam
    around it; where that is false (min_gain not reached, or the study of section 6.3 shows no gain) nothing moves.
    Invalid results, or results with IoU < 0.8 against the input, return the input."""
    q = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    shifts = np.zeros(4)
    if not p.get("enable", True) or img_gray is None or not valid_quad(q, 1.0):
        return C.order_quad(q) if np.isfinite(q).all() else q, shifts
    img = np.asarray(img_gray)
    if img.ndim != 2:
        raise ValueError(f"edge_refine: img_gray must be HxW, got shape {img.shape}")
    if img.dtype != np.float32:
        img = img.astype(np.float32)
    max_px, step = float(p["max_px"]), float(p["step_px"])
    if step <= 0 or max_px < 0:
        raise ValueError(f"edge_refine: step_px must be > 0 and max_px >= 0 (got {step}, {max_px})")
    nt = int(round(max_px / step))
    ts = np.arange(-nt, nt + 1, dtype=np.float64) * step             # symmetric grid containing exactly 0
    inner, outer = float(p["inner_px"]), float(p["outer_px"])
    trim, lam, min_gain = float(p["end_trim"]), float(p["lambda_px"]), float(p["min_gain"])
    cen = q.mean(axis=0)
    nxt = np.roll(q, -1, axis=0)
    dirs = nxt - q
    lens = np.linalg.norm(dirs, axis=1)
    normals = np.zeros((4, 2))
    for i in range(4):
        if lens[i] < 1e-9:
            continue
        u = dirs[i] / lens[i]
        nrm = np.array([u[1], -u[0]])
        if float(nrm @ ((q[i] + nxt[i]) / 2.0 - cen)) < 0:
            nrm = -nrm
        normals[i] = nrm
        if lens[i] < float(p["min_side_px"]):
            continue
        ns = int(max(8, round(lens[i] / 2.0)))
        a = np.linspace(trim, 1.0 - trim, ns)
        ps = q[i][None] + a[:, None] * dirs[i][None]                  # (ns, 2)
        pin = ps[None] + (ts - inner)[:, None, None] * nrm[None, None]
        pout = ps[None] + (ts + outer)[:, None, None] * nrm[None, None]
        resp = (_bilinear(img, pin) - _bilinear(img, pout)).mean(axis=1)       # (T,)
        score = resp - lam * np.abs(ts)
        best = np.flatnonzero(score >= score.max() - 1e-9)
        k = int(best[np.argmin(np.abs(ts[best]))])                    # ties -> the smallest move
        if resp[k] - resp[nt] >= min_gain:
            shifts[i] = ts[k]
    if not np.any(shifts != 0):
        return C.order_quad(q), shifts
    base = q + shifts[:, None] * normals                              # a point of every shifted edge line
    out = np.zeros((4, 2))
    for i in range(4):                                                # corner i = edge (i-1) x edge i
        j = (i - 1) % 4
        pt = _line_intersection(base[j], dirs[j], base[i], dirs[i])
        if pt is None:
            return C.order_quad(q), np.zeros(4)
        out[i] = pt
    if not valid_quad(out, 1.0) or C.poly_iou(out, q) < _EDGE_MIN_IOU:
        return C.order_quad(q), np.zeros(4)
    return C.order_quad(out), shifts


def luma(rgb: np.ndarray) -> np.ndarray:
    """BT.601 luma (float32 HxW) of an RGB image - the edge-refinement image of EO."""
    rgb = np.asarray(rgb)
    if rgb.ndim == 2:
        return rgb.astype(np.float32)
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


# ============================================================================ metrics
def corner_metrics(pred_quad, gt_quad) -> dict:
    """{corner_px, corner_px_max, area_ratio, iou, r}: mean / max corner distance after cyclic alignment (both
    quads ordered with C.order_quad first), area(pred) / area(gt), IoU and r = IoU * |gt ∩ pred| / |gt| (the
    grader's per-object localisation quality). Degenerate inputs give NaN distances and 0 overlap."""
    nan = float("nan")
    out = {"corner_px": nan, "corner_px_max": nan, "area_ratio": nan, "iou": 0.0, "r": 0.0}
    try:
        pq = np.asarray(pred_quad, dtype=np.float64).reshape(4, 2)
        gq = np.asarray(gt_quad, dtype=np.float64).reshape(4, 2)
    except ValueError:
        return out
    if not (np.isfinite(pq).all() and np.isfinite(gq).all()):
        return out
    pq, gq = C.order_quad(pq), C.order_quad(gq)
    d = np.linalg.norm(_align(pq, gq) - gq, axis=1)
    out["corner_px"], out["corner_px_max"] = float(d.mean()), float(d.max())
    ga = C.poly_area(gq)
    if ga > 0:
        out["area_ratio"] = float(C.poly_area(pq) / ga)
    A, B = C.to_shapely(pq), C.to_shapely(gq)
    if A.is_empty or B.is_empty or B.area <= 0:
        return out
    inter = float(A.intersection(B).area)
    union = float(A.area + B.area - inter)
    out["iou"] = inter / union if union > 0 else 0.0
    out["r"] = out["iou"] * inter / float(B.area)
    return out
