# -*- coding: utf-8 -*-
"""v20 white-point hotspot selection on the pseudo-colour test IR images - a LITERAL implementation of
docs/v20_hotspot/原理說明.md (training-free; no model, no GPU). Section map:

  2.1  is_pseudo_image             mean(max(B,G,R) - min(B,G,R)) > 2.0 on int16 BGR
  3.1  build_palette               fg max(B,G,R) > 14, 4000 random px / image (seed 0), BT.601 luma, 64 equal-quantile
                                   bins, per-bin per-channel BGR median, linear interpolation to 256 (0 = coldest)
  3.2  index_image / white_image   idx = nearest palette entry (squared BGR distance, fg only, background 0);
                                   w = min(B,G,R) of the raw uint8 pixels
  3.3  module_roi_mask             fillPoly (2-point box = rectangle), 5x5 erosion once, < 30 px -> unscored
  3.4  image_features              peak = P99.5(idx[m]) - median(idx[m]), wpeak = same on w; neighbour_z = wpeak_k
  4    pct / v20_rank / top_n      pct(x) = argsort(argsort(x)) / n (unscored = -inf), A = pct(peak),
                                   W = pct((pct(wpeak) + pct(wpeak_k)) / 2), score = max(A, W), top N over ALL modules
  4.1  relabel                     replace (doc 4.1) | union (doc 7 b): only labels of pseudo-colour IR objects change
  4.2  build_adjacency / temporal_votes   48x36 thumbnails -> top-6 correlation candidates -> ORB 1500 + Hamming
                                   crossCheck (>= 40) -> RANSAC homography 4.0 (>= 40 inliers); box -> H -> IoU >= 0.5;
                                   solar_panel with more hotspot than solar_panel votes -> hotspot (add only);
                                   adjacent_frames: sym = the vote's adjacency, own = each image's own verified edges
                                   (the doc-8.5 consistency statistic)
  8.4  simulate_pseudo             train gray -> fg P1-P99 auto-level -> test palette -> JPEG 95 round trip

    python -B src/s6v20_core.py prep [--workers N]     # step V20_palette: pseudo list + palette + test adjacency

Products: cache/v20/palette_v20.json, cache/v20/adjacency_test_pseudo.json (under the plan_v2 write root; the latter
holds both readings of "只在偽彩色影像之間找": pseudo_only = candidates searched among the pseudo-colour images,
all_test = the doc-8.2 search over all 696 test IR images restricted to its pseudo-pseudo pairs; temporal.search
picks the one used).
Config: configs/v20.yaml (+ $AICUP_V20_SET, a JSON object deep-merged last).
"""
from __future__ import annotations

import v2common as V  # noqa: E402  (must precede every v1 import, rule R2)

import argparse
import collections
import json
import os
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

C = V.C
CFG_PATH = V.V2_CODE / "configs" / "v20.yaml"
CACHE = V.V2 / "cache" / "v20"
PALETTE_JSON = CACHE / "palette_v20.json"
ADJ_JSON = CACHE / "adjacency_test_pseudo.json"
READINGS = ("scored_first", "knn_then_drop")
LABELS_IR = ("solar_panel", "hotspot")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] [s6v20] {msg}", flush=True)


# ----------------------------------------------------------------------------- config / paths
@lru_cache(maxsize=1)
def cfg() -> dict:
    """configs/v20.yaml, then $AICUP_V20_SET (JSON object) deep-merged. Treat as read-only."""
    import yaml
    if not CFG_PATH.exists():
        raise FileNotFoundError(f"{CFG_PATH} missing (v20 configuration)")
    c = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    extra = os.environ.get("AICUP_V20_SET", "").strip()
    if extra:
        d = json.loads(extra)
        if not isinstance(d, dict):
            raise ValueError("AICUP_V20_SET must be a JSON object")
        c = V.deep_merge(c, d)
    return c


def resolve(spec: str) -> Path:
    """Config path: absolute as is; "V1:rel" -> plan_v1/rel (read-only tree); else relative to the plan_v2 tree."""
    s = str(spec)
    if s.startswith("V1:"):
        return V.V1 / s[3:]
    p = Path(s).expanduser()
    return p if p.is_absolute() else V.V2 / p


def workers_default() -> int:
    return int(cfg().get("run", {}).get("workers", 12))


def read_bgr(path) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(f"cannot read image {path}")
    return im


def key_path(key: str) -> Path:
    split, mod, stem = C.parse_key(key)
    return C.raw_path(split, mod, stem)


def pmap(fn, tasks: list, workers: int, chunksize: int = 1) -> list:
    """Order-preserving map; a spawn pool (V.pool: workers import v2common first) when workers > 1."""
    if workers <= 1 or len(tasks) <= 1:
        return [fn(t) for t in tasks]
    with V.pool(min(workers, len(tasks))) as pool:
        return pool.map(fn, tasks, chunksize=chunksize)


def nan_to_none(x):
    """JSON-safe copy (NaN / inf -> None) of nested dicts / lists / numpy scalars."""
    if isinstance(x, dict):
        return {str(k): nan_to_none(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [nan_to_none(v) for v in x]
    if isinstance(x, np.ndarray):
        return nan_to_none(x.tolist())
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


# ----------------------------------------------------------------------------- 2.1 pseudo-colour test
def chroma(bgr: np.ndarray) -> float:
    px = bgr.astype(np.int16)
    return float((px.max(axis=2) - px.min(axis=2)).mean())


def is_pseudo_image(bgr: np.ndarray, thr: float | None = None) -> bool:
    return chroma(bgr) > (float(cfg()["pseudo"]["chroma_thr"]) if thr is None else float(thr))


def _chroma_worker(key: str):
    return key, chroma(read_bgr(key_path(key)))


def test_ir_keys() -> list:
    return [k for k in C.test_keys() if C.parse_key(k)[1] == "IR"]


# ----------------------------------------------------------------------------- 3.1 palette
def sample_fg(bgr: np.ndarray, rng, n: int, fg_thr: int) -> np.ndarray:
    """n random foreground pixels (max(B,G,R) > fg_thr) without replacement, BGR uint8 (k, 3)."""
    px = bgr[bgr.max(axis=2) > fg_thr]
    if len(px) > n:
        px = px[rng.choice(len(px), n, replace=False)]
    return px


def palette_from_samples(samples: np.ndarray, p: dict | None = None) -> tuple:
    """(pal (n_levels, 3) float64 BGR, bin colours (n_bins, 3), bin positions). Luma-sorted samples split into
    n_bins equal-quantile bins, per-bin per-channel median, linear interpolation to n_levels (0 = coldest)."""
    p = p or cfg()["palette"]
    s = np.asarray(samples, np.float64).reshape(-1, 3)
    nb, nl = int(p["n_bins"]), int(p["n_levels"])
    luma = s @ np.asarray(p["luma"], np.float64)
    if p.get("binning", "equal_count") == "equal_count":
        groups = np.array_split(np.argsort(luma, kind="stable"), nb)
    elif p["binning"] == "quantile_edges":
        edges = np.quantile(luma, np.linspace(0.0, 1.0, nb + 1))
        b = np.clip(np.searchsorted(edges, luma, side="right") - 1, 0, nb - 1)
        groups = [np.nonzero(b == i)[0] for i in range(nb)]
    else:
        raise ValueError(f"palette.binning must be equal_count | quantile_edges, got {p['binning']!r}")
    pos, cols = [], []
    for i, g in enumerate(groups):
        if len(g):
            pos.append(i * (nl - 1) / (nb - 1))
            cols.append(np.median(s[g], axis=0))
    pos, cols = np.asarray(pos, np.float64), np.asarray(cols, np.float64)
    lv = np.arange(nl, dtype=np.float64)
    pal = np.stack([np.interp(lv, pos, cols[:, ch]) for ch in range(3)], axis=1)
    return pal, cols, pos


def build_palette(keys: list, p: dict | None = None) -> dict:
    """doc 3.1 over the given pseudo-colour images (processed in the given order)."""
    p = p or cfg()["palette"]
    n, thr, seed = int(p["n_sample"]), int(p["fg_thr"]), int(p["seed"])
    rng = np.random.default_rng(seed)
    parts = []
    for k in keys:
        if p.get("sampling", "global_rng") == "per_image_rng":
            rng = np.random.default_rng(seed)
        parts.append(sample_fg(read_bgr(key_path(k)), rng, n, thr))
    samples = np.concatenate(parts, axis=0)
    pal, cols, pos = palette_from_samples(samples, p)
    return {"pal": pal, "bin_colours": cols, "bin_pos": pos, "n_samples": int(len(samples))}


def load_palette() -> np.ndarray:
    if not PALETTE_JSON.exists():
        raise FileNotFoundError(f"{PALETTE_JSON} missing - run step V20_palette (python -B src/s6v20_core.py prep)")
    return np.asarray(V.read_json(PALETTE_JSON)["pal"], np.float64)


def pseudo_test_keys() -> list:
    """The doc-2.1 pseudo-colour test IR keys recorded by step V20_palette (test_images.csv order)."""
    if not PALETTE_JSON.exists():
        raise FileNotFoundError(f"{PALETTE_JSON} missing - run step V20_palette (python -B src/s6v20_core.py prep)")
    return list(V.read_json(PALETTE_JSON)["pseudo_keys"])


# ----------------------------------------------------------------------------- 3.2 idx / w
def index_image(bgr: np.ndarray, pal: np.ndarray, fg_thr: int = 14, chunk: int = 4096) -> np.ndarray:
    """Palette index (uint8 HxW) of every fg pixel (max(B,G,R) > fg_thr): argmin of the squared BGR distance (first
    index on ties), background 0. Exact; distances are evaluated once per distinct colour of the image."""
    fg = bgr.max(axis=2) > fg_thr
    out = np.zeros(bgr.shape[:2], np.uint8)
    if not fg.any():
        return out
    px = bgr[fg].astype(np.int64)
    code = (px[:, 0] << 16) | (px[:, 1] << 8) | px[:, 2]
    u, inv = np.unique(code, return_inverse=True)
    uc = np.stack([(u >> 16) & 255, (u >> 8) & 255, u & 255], axis=1).astype(np.float64)
    pal = np.asarray(pal, np.float64)
    near = np.empty(len(u), np.int64)
    for a in range(0, len(u), chunk):
        d = ((uc[a:a + chunk, None, :] - pal[None, :, :]) ** 2).sum(axis=2)
        near[a:a + chunk] = d.argmin(axis=1)
    out[fg] = near[inv.reshape(-1)].astype(np.uint8)
    return out


def white_image(bgr: np.ndarray) -> np.ndarray:
    return bgr.min(axis=2)


# ----------------------------------------------------------------------------- 3.3 module mask
def quad_pts(pts) -> np.ndarray:
    """Polygon vertices (k, 2) float64; a 2-point box is the rectangle of its two opposite corners."""
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    if len(p) == 2:
        (x0, y0), (x1, y1) = p
        p = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)
    return p


def poly_int(pts, mode: str = "round") -> np.ndarray:
    q = quad_pts(pts)
    if mode == "round":
        q = np.rint(q)
    elif mode == "trunc":
        q = np.trunc(q)
    else:
        raise ValueError(f"mask.vertex_round must be round | trunc, got {mode!r}")
    return q.astype(np.int32)


def module_mask_full(pts, shape, p: dict | None = None) -> np.ndarray:
    """Reference implementation on the full image (bool HxW): fillPoly, erode, no size rule."""
    p = p or cfg()["mask"]
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [poly_int(pts, p["vertex_round"]).reshape(-1, 1, 2)], 1)
    k, it = int(p["erode_kernel"]), int(p["erode_iter"])
    if it > 0:
        m = cv2.erode(m, np.ones((k, k), np.uint8), iterations=it)
    return m.astype(bool)


def module_roi_mask(pts, shape, p: dict | None = None):
    """(y0, x0, bool mask) of the module inside a padded bounding box; identical to module_mask_full cropped to that
    box (the padding exceeds the erosion reach, image borders stay image borders). None when nothing is inside."""
    p = p or cfg()["mask"]
    q = poly_int(pts, p["vertex_round"])
    h, w = shape[:2]
    k, it = int(p["erode_kernel"]), int(p["erode_iter"])
    pad = (k // 2) * max(it, 0) + 2
    x0, x1 = max(int(q[:, 0].min()) - pad, 0), min(int(q[:, 0].max()) + pad + 1, w)
    y0, y1 = max(int(q[:, 1].min()) - pad, 0), min(int(q[:, 1].max()) + pad + 1, h)
    if x1 <= x0 or y1 <= y0:
        return None
    roi = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(roi, [(q - np.array([x0, y0], np.int32)).reshape(-1, 1, 2)], 1)
    if it > 0:
        roi = cv2.erode(roi, np.ones((k, k), np.uint8), iterations=it)
    return y0, x0, roi.astype(bool)


# ----------------------------------------------------------------------------- 3.4 features
def peak_of(v: np.ndarray, q: float = 99.5) -> float:
    """P_q(v) - median(v) (numpy default linear percentile interpolation)."""
    return float(np.percentile(v, q) - np.median(v))


def neighbour_z(cent: np.ndarray, vals: np.ndarray, reading: str = "scored_first", p: dict | None = None) -> np.ndarray:
    """Robust z of vals[i] vs its nearest modules of the same image (squared distance of the mean-vertex points,
    stable order on ties). NaN = unscored (own value missing or fewer than min_valid valid neighbours).
    reading scored_first: the k nearest among the scored modules; knn_then_drop: the k nearest of ALL modules,
    then the unscored ones are dropped."""
    p = p or cfg()["neighbours"]
    k, nmin = int(p["k"]), int(p["min_valid"])
    sc, fl = float(p["mad_scale"]), float(p["scale_floor"])
    vals = np.asarray(vals, np.float64)
    n = len(vals)
    z = np.full(n, np.nan)
    if n == 0:
        return z
    cent = np.asarray(cent, np.float64).reshape(n, 2)
    ok = np.isfinite(vals)
    d2 = ((cent[:, None, :] - cent[None, :, :]) ** 2).sum(axis=2)
    allidx = np.arange(n)
    for i in np.nonzero(ok)[0]:
        if reading == "scored_first":
            cand = allidx[ok & (allidx != i)]
            sel = cand[np.argsort(d2[i, cand], kind="stable")[:k]]
        elif reading == "knn_then_drop":
            cand = allidx[allidx != i]
            sel = cand[np.argsort(d2[i, cand], kind="stable")[:k]]
            sel = sel[ok[sel]]
        else:
            raise ValueError(f"neighbours.reading must be one of {READINGS}, got {reading!r}")
        if len(sel) < nmin:
            continue
        nb = vals[sel]
        med = float(np.median(nb))
        mad = float(np.median(np.abs(nb - med)))
        z[i] = (vals[i] - med) / max(sc * mad, fl)
    return z


def image_features(bgr: np.ndarray, polys: list, pal: np.ndarray, c: dict | None = None,
                   gray: np.ndarray | None = None) -> dict:
    """Per-module features of one image: n_px, peak, wpeak (NaN when unscored), wpeak_k for both neighbour readings,
    mean-vertex centre; `gray` given (simulation): also gpeak = P99.5 - median of the raw gray image."""
    c = c or cfg()
    pm, q, thr = c["mask"], float(c["features"]["q"]), int(c["palette"]["fg_thr"])
    idx = index_image(bgr, pal, thr)
    w = white_image(bgr)
    n = len(polys)
    npx = np.zeros(n, np.int64)
    peak, wpeak, gpeak = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    cent = np.zeros((n, 2), np.float64)
    for i, pts in enumerate(polys):
        cent[i] = np.asarray(pts, np.float64).reshape(-1, 2).mean(axis=0)
        r = module_roi_mask(pts, bgr.shape, pm)
        if r is None:
            continue
        y0, x0, m = r
        sl = (slice(y0, y0 + m.shape[0]), slice(x0, x0 + m.shape[1]))
        v = idx[sl][m]
        npx[i] = v.size
        if v.size < int(pm["min_px"]):
            continue
        peak[i] = peak_of(v, q)
        wpeak[i] = peak_of(w[sl][m], q)
        if gray is not None:
            gpeak[i] = peak_of(gray[sl][m], q)
    out = {"n_px": npx, "peak": peak, "wpeak": wpeak, "cx": cent[:, 0], "cy": cent[:, 1]}
    for rd in READINGS:
        out[f"wpeak_k_{rd}"] = neighbour_z(cent, wpeak, rd, c["neighbours"])
    if gray is not None:
        out["gpeak"] = gpeak
    return out


def _test_feat_worker(task: tuple) -> tuple:
    key, polys, pal, c = task
    return key, image_features(read_bgr(key_path(key)), polys, pal, c)


def features_frame(mods: dict, pal: np.ndarray, workers: int, c: dict | None = None):
    """mods: key -> [(obj index, points, label)] of pseudo-colour test images -> one row per module (DataFrame in
    key order, then object order) with the features of image_features()."""
    import pandas as pd
    c = c or cfg()
    tasks = [(k, [m[1] for m in ms], pal, c) for k, ms in mods.items()]
    res = dict(pmap(_test_feat_worker, tasks, workers))
    rows = []
    for k, ms in mods.items():
        f = res[k]
        for i, (j, pts, lab) in enumerate(ms):
            r = {"key": k, "obj": int(j), "label": lab}
            for col, arr in f.items():
                r[col] = arr[i]
            rows.append(r)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 4 global ranking
def pct(x, kind: str | None = None) -> np.ndarray:
    """argsort(argsort(x)) / n over ALL entries; NaN / missing -> -inf (ranked last). kind None / 'quicksort' =
    numpy's default (exactly the doc's formula); 'stable' for a deterministic tie order."""
    a = np.asarray(x, np.float64)
    a = np.where(np.isfinite(a), a, -np.inf)
    n = len(a)
    if n == 0:
        return a
    kw = {} if kind in (None, "", "default", "quicksort") else {"kind": kind}
    return np.argsort(np.argsort(a, **kw), **kw) / n


def v20_rank(peak, wpeak, wpeak_k, kind: str | None = None) -> dict:
    """A = pct(peak); M = (pct(wpeak) + pct(wpeak_k)) / 2; W = pct(M); score = max(A, W)."""
    A = pct(peak, kind)
    M = (pct(wpeak, kind) + pct(wpeak_k, kind)) / 2.0
    W = pct(M, kind)
    return {"A": A, "M": M, "W": W, "score": np.maximum(A, W)}


def top_n(score, n: int) -> np.ndarray:
    """Boolean mask of the n highest scores (stable order on ties)."""
    s = np.asarray(score, np.float64)
    sel = np.zeros(len(s), bool)
    sel[np.argsort(-s, kind="stable")[:max(0, int(n))]] = True
    return sel


def rank_frame(df, reading: str | None = None, kind: str | None = None, n: int | None = None):
    """Adds A, M, W, score, sel (top n) to a features frame of ALL pseudo-colour modules (in place, returned)."""
    c = cfg()
    reading = reading or c["neighbours"]["reading"]
    kind = kind if kind is not None else c["select"].get("argsort_kind")
    n = int(c["select"]["n"]) if n is None else int(n)
    r = v20_rank(df["peak"].to_numpy(), df["wpeak"].to_numpy(), df[f"wpeak_k_{reading}"].to_numpy(), kind)
    for k_, v_ in r.items():
        df[k_] = v_
    df["sel"] = top_n(r["score"], n)
    return df


# ----------------------------------------------------------------------------- 4.1 relabel
def relabel(labels: list, selected: list, variant: str) -> list:
    """New labels of one image's modules. replace (doc 4.1): selected -> hotspot, every other module -> solar_panel.
    union (doc 7 b): hotspots stay, selected solar_panels -> hotspot."""
    if variant == "replace":
        return ["hotspot" if s else "solar_panel" for s in selected]
    if variant == "union":
        return ["hotspot" if (s or lab == "hotspot") else "solar_panel" for lab, s in zip(labels, selected)]
    raise ValueError(f"variant must be replace | union, got {variant!r}")


# ----------------------------------------------------------------------------- 4.2 adjacent frames
def thumb(gray: np.ndarray, wh=(48, 36)) -> np.ndarray:
    t = cv2.resize(gray, (int(wh[0]), int(wh[1])), interpolation=cv2.INTER_AREA).astype(np.float64).ravel()
    t = t - t.mean()
    nrm = float(np.linalg.norm(t))
    return t / nrm if nrm > 0 else t


def gray_of(path) -> np.ndarray:
    return cv2.cvtColor(read_bgr(path), cv2.COLOR_BGR2GRAY)


def _thumb_worker(task: tuple) -> tuple:
    key, path, wh = task
    return key, thumb(gray_of(path), wh)


def orb_of(gray: np.ndarray, n: int):
    orb = cv2.ORB_create(nfeatures=int(n))
    kp, des = orb.detectAndCompute(gray, None)
    return np.array([k_.pt for k_ in kp], np.float32).reshape(-1, 2), des


def verify_pair(pa, da, pb, db, p: dict) -> dict:
    """ORB crossCheck matches a -> b, then a RANSAC homography a -> b. ok = enough matches and inliers."""
    out = {"n_matches": 0, "n_inliers": 0, "ok": False, "H": None}
    if da is None or db is None or len(da) == 0 or len(db) == 0:
        return out
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    out["n_matches"] = len(m)
    if len(m) < int(p["min_matches"]):
        return out
    src = pa[[x.queryIdx for x in m]].reshape(-1, 1, 2)
    dst = pb[[x.trainIdx for x in m]].reshape(-1, 1, 2)
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, float(p["ransac_reproj"]))
    if H is None or inl is None:
        return out
    out["n_inliers"] = int(inl.sum())
    out["H"] = H
    out["ok"] = out["n_inliers"] >= int(p["min_inliers"])
    return out


def _adj_worker(task: tuple) -> list:
    """One image vs its candidates (ORB recomputed per task: deterministic, avoids shipping descriptors)."""
    key, path, cands, p = task
    pa, da = orb_of(gray_of(path), p["orb_features"])
    res = []
    for kb, pb_path in cands:
        pb, db = orb_of(gray_of(pb_path), p["orb_features"])
        r = verify_pair(pa, da, pb, db, p)
        res.append({"a": key, "b": kb, "ok": bool(r["ok"]), "n_matches": r["n_matches"], "n_inliers": r["n_inliers"],
                    "H": None if r["H"] is None else np.asarray(r["H"], np.float64).tolist()})
    return res


def build_adjacency(keys: list, workers: int, p: dict | None = None, paths: dict | None = None) -> dict:
    """Adjacent frames among `keys` (doc 4.2). -> {"keys", "candidates": {a: [b...]}, "edges": [directed a -> b
    records incl. rejected ones], "pairs": unordered verified pairs, "n_images_with_adjacent"}."""
    p = p or cfg()["temporal"]
    paths = paths or {k: str(key_path(k)) for k in keys}
    keys = list(keys)
    th = dict(pmap(_thumb_worker, [(k, paths[k], tuple(p["thumb_wh"])) for k in keys], workers, chunksize=8))
    T = np.stack([th[k] for k in keys]) if keys else np.zeros((0, 1))
    corr = T @ T.T
    np.fill_diagonal(corr, -np.inf)
    top = int(p["top_k"])
    cands = {}
    for i, k in enumerate(keys):
        order = [j for j in np.argsort(-corr[i], kind="stable") if j != i][:top]
        cands[k] = [keys[j] for j in order]
    tasks = [(k, paths[k], [(b, paths[b]) for b in cands[k]], p) for k in keys]
    edges = [e for res in pmap(_adj_worker, tasks, workers) for e in res]
    pairs = sorted({tuple(sorted((e["a"], e["b"]))) for e in edges if e["ok"]})
    with_adj = sorted({k for pr in pairs for k in pr})
    return {"keys": keys, "candidates": cands, "edges": edges, "pairs": [list(x) for x in pairs],
            "n_pairs": len(pairs), "n_images_with_adjacent": len(with_adj),
            "params": {k: p[k] for k in ("thumb_wh", "top_k", "orb_features", "min_matches", "ransac_reproj",
                                         "min_inliers")}}


ADJ_MODES = ("sym", "own")


def adjacent_frames(adj: dict, mode: str = "sym") -> dict:
    """key -> [(adjacent key, H mapping key -> adjacent key)] (sorted by adjacent key).
    sym (default; the doc-4.2 vote): a verified directed edge uses its own homography; the reverse direction of a pair
        verified only one way uses the inverse (every verified pair is adjacent in both directions).
    own (the doc-8.5 consistency statistic): only each image's OWN verified edges, i.e. its top-k candidates that
        passed ORB + RANSAC (with the pair rate of s6v20_validate.consistency it reproduces the doc's 8.5 table)."""
    if mode not in ADJ_MODES:
        raise ValueError(f"adjacent_frames mode must be one of {ADJ_MODES}, got {mode!r}")
    own = {}
    for e in adj["edges"]:
        if e["ok"]:
            own[(e["a"], e["b"])] = np.asarray(e["H"], np.float64)
    out = collections.defaultdict(dict)
    for (a, b), H in own.items():
        out[a][b] = H
    if mode == "sym":
        for (a, b), H in own.items():
            if a not in out[b]:
                try:
                    out[b][a] = np.linalg.inv(H)
                except np.linalg.LinAlgError:
                    pass
    return {k: sorted(v.items(), key=lambda t: t[0]) for k, v in out.items()}


def geom(pts):
    """shapely polygon with the grader's conversion (2 points -> rectangle, invalid -> buffer(0))."""
    return C.to_shapely([(float(x), float(y)) for x, y in np.asarray(pts, np.float64).reshape(-1, 2)])


def transform_pts(pts, H: np.ndarray) -> np.ndarray:
    q = quad_pts(pts).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(q, np.asarray(H, np.float64)).reshape(-1, 2)


class ImageBoxes:
    """Shapely geometries + STRtree of one image's boxes (best-IoU lookup)."""

    def __init__(self, polys: list):
        from shapely import STRtree
        self.g = [geom(p_) for p_ in polys]
        self.tree = STRtree(self.g) if self.g else None

    def best(self, g) -> tuple:
        if self.tree is None or g.is_empty:
            return 0.0, -1
        bi, bj = 0.0, -1
        for j in self.tree.query(g):
            h = self.g[int(j)]
            inter = g.intersection(h).area
            u = g.area + h.area - inter
            iou = inter / u if u > 0 else 0.0
            if iou > bi:
                bi, bj = iou, int(j)
        return bi, bj


def correspondences(polys: dict, adjf: dict, iou_thr: float) -> list:
    """[(key, i, adjacent key, j, iou)] for every box i of `key` whose box transformed into an adjacent frame has
    best IoU >= iou_thr with box j of that frame."""
    boxes = {k: ImageBoxes(v) for k, v in polys.items()}
    out = []
    for k, ps in polys.items():
        for kb, H in adjf.get(k, ()):
            if kb not in boxes:
                continue
            for i, pts in enumerate(ps):
                t = transform_pts(pts, H)
                if not np.isfinite(t).all():
                    continue
                iou, j = boxes[kb].best(geom(t))
                if j >= 0 and iou >= iou_thr:
                    out.append((k, i, kb, j, float(iou)))
    return out


def temporal_votes(polys: dict, labels: dict, adjf: dict, iou_thr: float) -> dict:
    """(key, i) -> {"hot": n, "panel": n, "hot_refs": [(adjacent key, j, iou)]} for every box with >= 1 vote."""
    votes = {}
    for k, i, kb, j, iou in correspondences(polys, adjf, iou_thr):
        v = votes.setdefault((k, i), {"hot": 0, "panel": 0, "hot_refs": []})
        if labels[kb][j] == "hotspot":
            v["hot"] += 1
            v["hot_refs"].append((kb, j, iou))
        else:
            v["panel"] += 1
    return votes


def temporal_adds(polys: dict, labels: dict, adjf: dict, iou_thr: float) -> dict:
    """doc 4.2 (--mode add): (key, i) of every solar_panel whose hotspot votes outnumber its solar_panel votes ->
    its vote record. Votes use the labels as given (after 4.1); nothing is removed."""
    votes = temporal_votes(polys, labels, adjf, iou_thr)
    return {ki: v for ki, v in votes.items() if labels[ki[0]][ki[1]] == "solar_panel" and v["hot"] > v["panel"]}


# ----------------------------------------------------------------------------- 8.4 simulator
def simulate_pseudo(gray: np.ndarray, pal: np.ndarray, s: dict | None = None) -> np.ndarray:
    """Train gray -> fg (gray > fg_thr) P1-P99 linear auto-level to 0..255 -> palette colours (background black) ->
    JPEG round trip -> BGR uint8."""
    s = s or cfg()["sim"]
    fg = gray > int(s["fg_thr"])
    col = np.zeros(gray.shape[:2] + (3,), np.uint8)
    if fg.any():
        v = gray[fg].astype(np.float64)
        lo, hi = np.percentile(v, [float(s["auto_level"][0]), float(s["auto_level"][1])])
        lev = (v - lo) / (hi - lo) * 255.0 if hi > lo else np.zeros_like(v)
        lev = np.clip(np.rint(lev), 0, 255).astype(np.int64)
        pal8 = np.clip(np.rint(np.asarray(pal, np.float64)), 0, 255).astype(np.uint8)
        col[fg] = pal8[np.clip(lev, 0, len(pal8) - 1)]
    ok, enc = cv2.imencode(".jpg", col, [cv2.IMWRITE_JPEG_QUALITY, int(s["jpeg_quality"])])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def _sim_feat_worker(task: tuple) -> tuple:
    key, polys, pal, c = task
    gray = cv2.cvtColor(read_bgr(key_path(key)), cv2.COLOR_BGR2GRAY)
    return key, image_features(simulate_pseudo(gray, pal, c["sim"]), polys, pal, c, gray=gray)


# ----------------------------------------------------------------------------- submissions
def load_submission(path) -> tuple:
    """(dict, raw bytes, compact) where compact = the file equals its compact re-serialisation."""
    raw = Path(path).read_bytes()
    sub = json.loads(raw.decode("utf-8"))
    return sub, raw, dumps_compact(sub) == raw


def dumps_compact(obj) -> bytes:
    """The serialisation of v1 stage5_submit.write_submission (UTF-8, no BOM, compact separators)."""
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def pseudo_modules(sub: dict, keys: list) -> dict:
    """key -> [(obj index, points, label)] of the solar_panel / hotspot objects of the given pseudo-colour keys."""
    out = collections.OrderedDict()
    for k in keys:
        out[k] = [(j, o["points"], o["label"]) for j, o in enumerate(sub.get(k, [])) if o["label"] in LABELS_IR]
    return out


# ----------------------------------------------------------------------------- step V20_palette
def prep(workers: int) -> dict:
    t0 = time.time()
    c = cfg()
    keys = test_ir_keys()
    ch = dict(pmap(_chroma_worker, keys, workers, chunksize=8))
    thr = float(c["pseudo"]["chroma_thr"])
    pseudo = [k for k in keys if ch[k] > thr]
    v1 = [k for k in keys if V.is_pseudo(k)]
    agree = set(pseudo) == set(v1)
    log(f"2.1 pseudo-colour test IR: {len(pseudo)} of {len(keys)} (v1 ir_palette_info: {len(v1)}, identical: {agree});"
        f" chroma pseudo min {min(ch[k] for k in pseudo):.2f}, gray max "
        f"{max([ch[k] for k in keys if k not in set(pseudo)] or [0.0]):.2f}")
    if not agree:
        log("WARN the doc-2.1 pseudo-colour set differs from v1's ir_palette_info (the doc's criterion is used)")
    pb = build_palette(pseudo, c["palette"])
    pal = pb["pal"]
    luma = pal @ np.asarray(c["palette"]["luma"], np.float64)
    log(f"3.1 palette from {pb['n_samples']} px: pal[0] BGR {np.round(pal[0], 1).tolist()}  pal[128] "
        f"{np.round(pal[128], 1).tolist()}  pal[255] {np.round(pal[255], 1).tolist()}  luma monotone "
        f"{bool(np.all(np.diff(luma) >= -1e-9))}")
    V.write_json(PALETTE_JSON, nan_to_none({
        "pal": pal, "bin_colours": pb["bin_colours"], "bin_pos": pb["bin_pos"], "n_samples": pb["n_samples"],
        "pseudo_keys": pseudo, "n_test_ir": len(keys), "chroma": ch, "pseudo_equals_v1": agree,
        "params": {"pseudo": c["pseudo"], "palette": c["palette"]}}))
    adj = {"pseudo_only": build_adjacency(pseudo, workers, c["temporal"]),
           "all_test": restrict_adjacency(build_adjacency(keys, workers, c["temporal"]), pseudo)}
    V.write_json(ADJ_JSON, nan_to_none(adj))
    for s_, a_ in adj.items():
        log(f"4.2 adjacency ({s_}): {a_['n_pairs']} pseudo-colour pairs, {a_['n_images_with_adjacent']} of "
            f"{len(pseudo)} images with an adjacent frame (doc: 288 pairs, 182 images)" +
            (f"; whole search {a_['search_all']['n_pairs']} pairs / {a_['search_all']['n_images_with_adjacent']} "
             f"images, kinds {a_['search_all']['pair_kinds']} (doc 1,148 / 578, no pseudo-gray pair)"
             if "search_all" in a_ else ""))
    log(f"prep done [{time.time() - t0:.0f}s]")
    return {"n_pseudo": len(pseudo), **{s_: (a_["n_pairs"], a_["n_images_with_adjacent"]) for s_, a_ in adj.items()}}


def restrict_adjacency(adj: dict, keep: list) -> dict:
    """The pairs of an adjacency search whose two images are both in `keep` (doc 8.2: the 288 pseudo-colour pairs of
    the all-image near-duplicate search). The statistics of the whole search are kept under "search_all"."""
    ks = set(keep)
    kinds = collections.Counter("-".join(sorted(("pseudo" if a in ks else "gray") for a in pr)) for pr in adj["pairs"])
    pairs = [pr for pr in adj["pairs"] if pr[0] in ks and pr[1] in ks]
    return {"keys": [k for k in adj["keys"] if k in ks],
            "candidates": {k: v for k, v in adj["candidates"].items() if k in ks},
            "edges": [e for e in adj["edges"] if e["a"] in ks and e["b"] in ks],
            "pairs": pairs, "n_pairs": len(pairs), "n_images_with_adjacent": len({k for pr in pairs for k in pr}),
            "params": adj["params"],
            "search_all": {"n_images": len(adj["keys"]), "n_pairs": adj["n_pairs"],
                           "n_images_with_adjacent": adj["n_images_with_adjacent"], "pair_kinds": dict(kinds)}}


def load_adjacency(search: str | None = None) -> dict:
    """Adjacency of the pseudo-colour test images for temporal.search (pseudo_only | all_test)."""
    search = search or cfg()["temporal"]["search"]
    if not ADJ_JSON.exists():
        raise FileNotFoundError(f"{ADJ_JSON} missing - run step V20_palette (python -B src/s6v20_core.py prep)")
    d = V.read_json(ADJ_JSON)
    if search not in d:
        raise KeyError(f"temporal.search must be one of {sorted(d)}, got {search!r}")
    return d[search]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prep"])
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    if a.cmd == "prep":
        prep(a.workers or workers_default())


if __name__ == "__main__":
    main()
