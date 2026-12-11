# -*- coding: utf-8 -*-
"""thermal_v3: gain-free, neighbour-relative module heat features for IR (contract: SCHEMAS_V2.md section 5.4, WP-B).

    ir_module_features_v3(gray, quads, mask, rgb, params, legacy)   one row per quad (the module set of the call)
    features_for_set(split, stem, view, quads)                      cached-image convenience loader
    load_ecdf() / ecdf_ref(domain, split) / ecdf_levels(df, domain, split)   label-free reference levels u3

Why v3 (v1 `thermal_v2` measured on the pseudo-colour domain): v2 ranks modules by the top 0.5 % peak; on an
AGC-saturated image every module's peak sits at the palette's white end (junction boxes), so `v2_zknn` is 0 for
real hotspots. v3 uses the P80..P99 rises over the module median, divided by the image's in-mask IQR (camera-gain
proxy), their robust z against the k nearest modules, the excess share of pixels whose rise over the module's OWN
median exceeds the neighbours' typical P99 rise, the white-core excess, and the hot-region shape at that threshold.
The reference level u3_raw averages the ECDF levels of `level_cols` (peak, neighbour-relative, area, saturation).

Pure numpy / cv2 / pandas; no file IO except the loaders. Safe in pool workers.
"""
from __future__ import annotations

import v2common as V  # noqa: F401  (must be the first project import: rule R2)

from functools import lru_cache

import numpy as np
import pandas as pd

import thermal_v2 as TV

C = V.C

_TV_KEYS = ("inset_rule", "shift_bits", "rect_min_long", "rect_max_long", "rect_min_short", "blob_min_rel", "blob_cap")
PARAMS: dict = {**{k: TV.PARAMS[k] for k in _TV_KEYS}, **V.cfg()["stage1"]["thermal_v3"]}

_Q = (99, 95, 90, 80)
FEATURE_COLS_V3: list = (["v3_d99_n", "v3_d95_n", "v3_d90_n", "v3_d80_n",
                          "v3_zknn_d99", "v3_zknn_d95", "v3_zknn_d90", "v3_zknn_d80",
                          "v3_zglob_d90", "v3_hot_excess", "v3_zknn_hot", "v3_white_excess",
                          "g3_axis_ratio", "g3_through_long", "g3_through_short", "g3_n_blobs_norm"])
AUX_COLS_V3: list = ["v3_n_px", "v3_p50", "v3_d99", "v3_d95", "v3_d90", "v3_d80", "v3_hot_frac", "v3_white_frac",
                     "v3_n_nb", "v3_scale", "v3_thr", "v3_zmax"]
LEGACY_COLS: list = ["v2_zknn", "v2_dself", "v2_dself_n", "v2_zglob", "v2_sat_frac", "geo_hot_area_frac",
                     "low_res_flag"]
SLOG_COLS_V3: set = {"v3_d99_n", "v3_d95_n", "v3_d90_n", "v3_d80_n", "v3_zknn_d99", "v3_zknn_d95", "v3_zknn_d90",
                     "v3_zknn_d80", "v3_zknn_hot", "v3_zglob_d90"}
LEVEL_COLS: list = ["u3_d99", "u3_z95", "u3_hot", "u3_raw", "u_v2", "u3", "v3_score"]
V2_ECDF_COLS = ("v2_dself", "v2_zknn")
MIN_PX = 2                                             # fewer in-mask pixels -> the module has no pixel set
ECDF_REFS = ("IR_gray", "IR_pseudo", "IR_pseudo_test")


def score_cols() -> list:
    """The three columns behind the component levels u3_d99, u3_z95, u3_hot (cfg.stage1.thermal_v3.score_cols)."""
    c = list(PARAMS["score_cols"])
    if len(c) != 3:
        raise ValueError(f"stage1.thermal_v3.score_cols must name exactly 3 columns, got {c}")
    return c


def level_cols() -> list:
    """The columns whose mean reference level is u3_raw (cfg.stage1.thermal_v3.level_cols; default: score_cols)."""
    return list(PARAMS.get("level_cols") or score_cols())


def ecdf_cols() -> list:
    """Every column a reference ECDF is stored for: score_cols + level_cols + the legacy v2 pair (no duplicates)."""
    out = []
    for c in score_cols() + level_cols() + list(V2_ECDF_COLS):
        if c not in out:
            out.append(c)
    return out


def _p(params: dict | None) -> dict:
    return {**PARAMS, **(params or {})}


def _poly(pts) -> np.ndarray:
    """(N,2) float64 polygon; a 2-point labelme shape is its axis-aligned box (same rule as thermal_v2)."""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(p) == 2:
        (x0, y0), (x1, y1) = p
        x0, x1, y0, y1 = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
        p = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
    return p


def knn_sets(cen: np.ndarray, k: int) -> np.ndarray:
    """bool (n, n): near[i, j] = j is one of the k nearest OTHER modules of i by centroid distance (k capped at
    n - 1; modules tied with the k-th distance are all included, exactly as thermal_v2.knn_robust_z, so the result
    does not depend on the input order)."""
    n = len(cen)
    near = np.zeros((n, n), bool)
    if n <= 1:
        return near
    kk = int(min(k, n - 1))
    D = np.linalg.norm(cen[:, None, :] - cen[None, :, :], axis=2)
    np.fill_diagonal(D, np.inf)
    dk = np.partition(D, kk - 1, axis=1)[:, kk - 1]
    return D <= dk[:, None] * (1.0 + 1e-9) + 1e-9


def _frac_ge(sorted_v: np.ndarray, thr: float) -> float:
    """mean(v >= thr) for an ascending array."""
    n = sorted_v.size
    return float(n - np.searchsorted(sorted_v, thr, side="left")) / n if n else 0.0


def _empty() -> pd.DataFrame:
    cols = FEATURE_COLS_V3 + AUX_COLS_V3
    return pd.DataFrame({c: pd.Series(dtype="float64") for c in cols})


def ir_module_features_v3(gray: np.ndarray, quads: list, mask=None, rgb: np.ndarray | None = None,
                          params: dict | None = None, legacy: bool = True) -> pd.DataFrame:
    """One row per quad, in input order. Columns FEATURE_COLS_V3 + AUX_COLS_V3 (+ LEGACY_COLS when `legacy`).
    The module set of the call is `quads` (neighbours = the other quads): pass the fused, de-duplicated candidate
    set of ONE image. gray: uint8 HxW inverted IR gray (0 = background); mask: bool HxW (default gray > 14);
    rgb: the image the white-core columns are measured on (None -> R = G = B = gray).
    A module with fewer than MIN_PX in-mask pixels (off-mask / off-image quad) has v3_n_px = 0 and every feature
    0, the v1 LEGACY columns included (except the geometric low_res_flag)."""
    p = _p(params)
    I = np.asarray(gray)
    if I.ndim == 3:
        I = I[..., 0]
    if I.dtype != np.uint8:
        I = np.clip(np.rint(I), 0, 255).astype(np.uint8)
    H, W = I.shape
    M = (I > C.BLACK_THR) if mask is None else np.asarray(mask, dtype=bool)
    if M.shape != (H, W):
        raise ValueError(f"mask shape {M.shape} != image shape {(H, W)}")
    quads = list(quads)
    n = len(quads)
    if n == 0:
        df = _empty()
        if legacy:
            for c in LEGACY_COLS:
                df[c] = pd.Series(dtype="float64")
        return df
    if rgb is not None:
        rgb = np.asarray(rgb)
        if rgb.ndim == 2:
            rgb = None
        elif rgb.shape[:2] != (H, W):
            raise ValueError(f"rgb shape {rgb.shape[:2]} != gray shape {(H, W)}")
    wr, wg, wb = (float(x) for x in p["white_rgb"])
    if rgb is None:
        white = (I > wr) & (I > wg) & (I > wb)
    else:
        white = (rgb[..., 0] > wr) & (rgb[..., 1] > wg) & (rgb[..., 2] > wb)
    vm = I[M]
    if vm.size:
        q25, q75 = (float(x) for x in np.percentile(vm, [25, 75]))
    else:
        q25 = q75 = 0.0
    S = max(q75 - q25, float(p["iqr_floor"]))
    I32 = I.astype(np.float32)
    hot_q = float(p["hot_ref_q"])

    # ---- pass 1: pixel sets, level statistics
    polys, vals = [], []
    P = np.zeros((n, 5), np.float64)                      # P50, P80, P90, P95, P99
    pref = np.zeros(n, np.float64)                        # the hot_ref_q percentile (P99 by default)
    n_px = np.zeros(n, np.int64)
    wfrac = np.zeros(n, np.float64)
    cen = np.zeros((n, 2), np.float64)
    for i, pts in enumerate(quads):
        poly0 = _poly(pts)
        polys.append(poly0)
        cen[i] = TV._centroid(poly0) if len(poly0) else 0.0
        if len(poly0) == 0:
            vals.append(np.zeros(0, np.float32))
            continue
        short, _ = TV.module_sides(poly0)
        poly, _ = TV.inset_polygon(poly0, TV.inset_for(short, p))
        (y0, y1, x0, x1), sel, _ = TV.module_pixels((H, W), M, poly, p["shift_bits"])
        # v1 module_pixels never returns an empty set: with < 2 in-mask pixels it falls back to the whole polygon
        # (background zeros) or to the centroid pixel. One in-mask pixel among zeros then reads as a huge P99 rise
        # (measured on a synthetic off-mask quad: v3_zmax 62). Such a module has no pixel set: Ω_m is empty.
        sel = sel & M[y0:y1, x0:x1]
        if int(sel.sum()) < MIN_PX:
            vals.append(np.zeros(0, np.float32))
            continue
        v = np.sort(I32[y0:y1, x0:x1][sel])
        vals.append(v)
        n_px[i] = v.size
        if v.size:
            P[i] = np.percentile(v, [50, 80, 90, 95, 99])
            pref[i] = P[i, 4] if hot_q == 99 else float(np.percentile(v, hot_q))
            wfrac[i] = float(white[y0:y1, x0:x1][sel].mean())
    ok = n_px > 0
    act = np.nonzero(ok)[0]                               # modules with a pixel set; the others are nobody's
    m = len(act)                                          # neighbour and keep every feature at 0
    cen_a, P_a = cen[act], P[act]
    d = {99: P_a[:, 4] - P_a[:, 0], 95: P_a[:, 3] - P_a[:, 0], 90: P_a[:, 2] - P_a[:, 0], 80: P_a[:, 1] - P_a[:, 0]}

    def full(x) -> np.ndarray:
        o = np.zeros(n, np.float64)
        o[act] = x
        return o

    # ---- neighbour-relative z's
    k = int(p["knn_k"])
    near = knn_sets(cen_a, k)
    n_nb = int(min(k, max(m - 1, 0)))
    z_ok = n_nb >= int(p["knn_min_n"])
    floor = max(float(p["mad_floor_abs"]), float(p["mad_floor_rel"]) * S)
    out = {}
    for xx in _Q:
        out[f"v3_d{xx}_n"] = full(d[xx] / S)
        out[f"v3_zknn_d{xx}"] = full(TV.knn_robust_z(d[xx], cen_a, k, floor)) if z_ok else np.zeros(n)
        out[f"v3_d{xx}"] = full(d[xx])
    out["v3_zglob_d90"] = full(TV.robust_z(d[90], floor)) if m >= 3 else np.zeros(n)

    # ---- hot threshold: a rise over the module's OWN median that exceeds the neighbours' typical P99 rise.
    # (A threshold on the absolute level - neighbours' P99 + margin - fires on uniformly warmer modules, i.e. on the
    # warm zone, and ranks the small G02 hotspots below them: measured top-k recall 0.32 on G02.)
    margin = max(float(p["hot_margin_abs"]), float(p["hot_margin_rel"]) * S)
    cap = float(p["hot_cap"])
    dref = pref[act] - P_a[:, 0]                          # the hot_ref_q rise of every module (d99 by default)
    thr = np.zeros(n)
    hot_frac = np.zeros(n)
    nb_hot = np.zeros(n)
    white_ex = np.zeros(n)
    for a, i in enumerate(act):
        nb = np.nonzero(near[a])[0]                       # positions in `act`
        if len(nb):
            rise = float(np.median(dref[nb])) + margin
            thr[i] = min(P[i, 0] + rise, cap)
            nb_hot[i] = float(np.median([_frac_ge(vals[j], min(P[j, 0] + rise, cap)) for j in act[nb]]))
            white_ex[i] = wfrac[i] - float(np.median(wfrac[act[nb]]))
        else:
            thr[i] = min(P[i, 0] + 1.5 * S, cap)
            white_ex[i] = wfrac[i]
        hot_frac[i] = _frac_ge(vals[i], thr[i])
    out["v3_hot_excess"] = np.maximum(hot_frac - nb_hot, 0.0)
    out["v3_zknn_hot"] = full(TV.knn_robust_z(hot_frac[act], cen_a, k, float(p["hot_z_mad_floor"]))) if z_ok \
        else np.zeros(n)
    out["v3_white_excess"] = white_ex

    # ---- hot-region shape in the rectified module frame (threshold >=, no low-resolution zeroing)
    geo = np.zeros((n, 4), np.float64)
    blob_cap = float(p["blob_cap"])
    for i in range(n):
        if not ok[i] or len(polys[i]) < 3:
            continue
        R, _ = TV.rectified_hot(I32, polys[i], float(thr[i]), p)
        hot = R >= thr[i]
        if int(hot.sum()) < int(p["blob_min_px"]):
            continue
        g = TV.hot_geometry(hot, p)
        geo[i] = (g["geo_axis_ratio"], g["geo_through_long"], g["geo_through_short"],
                  min(g["geo_n_blobs"], blob_cap) / blob_cap)
    for j, c in enumerate(("g3_axis_ratio", "g3_through_long", "g3_through_short", "g3_n_blobs_norm")):
        out[c] = geo[:, j]

    out["v3_n_px"] = n_px.astype(np.float64)
    out["v3_p50"] = P[:, 0]
    out["v3_hot_frac"] = hot_frac
    out["v3_white_frac"] = wfrac
    out["v3_n_nb"] = np.full(n, float(n_nb))              # neighbours among the modules that have a pixel set
    out["v3_scale"] = np.full(n, S)
    out["v3_thr"] = thr
    out["v3_zmax"] = np.maximum(out["v3_zknn_d99"], out["v3_zknn_d95"])
    df = pd.DataFrame({c: np.asarray(out[c], dtype=np.float64) for c in FEATURE_COLS_V3 + AUX_COLS_V3})
    # a module without a pixel set carries no evidence: every feature is 0 by construction (v3_n_px = 0 tells why)
    if legacy:
        leg = TV.ir_module_features(I, quads, M).reset_index(drop=True)
        for c in LEGACY_COLS:
            df[c] = leg[c].to_numpy(np.float64)
        if not ok.all():                                  # same rule for the v1 columns (they feed u3 / u_v2);
            df.loc[~ok, [c for c in LEGACY_COLS if c != "low_res_flag"]] = 0.0   # low_res_flag is pure geometry
    bad = [c for c in df.columns if not np.isfinite(df[c].to_numpy()).all()]
    if bad:
        raise FloatingPointError(f"ir_module_features_v3 produced non-finite values in {bad}")
    return df


def features_for_set(split: str, stem: str, view: str, quads: list, params: dict | None = None) -> pd.DataFrame:
    """v3 (+ legacy) features of a module set of one cached image: gray = V.load_ir(view_kind("gray", view)),
    mask = V.load_mask, white-core image = V.load_ir_rgb(split, stem, view)."""
    gray = V.load_ir(V.view_kind("gray", view), split, stem)
    mask = V.load_mask(split, "IR", stem)
    rgb = V.load_ir_rgb(split, stem, view)
    return ir_module_features_v3(gray, quads, mask, rgb, params)


# ----------------------------------------------------------------------------- reference ECDF levels
def ecdf_path():
    return V.V2_CACHE / "thermal_v3_ecdf.json"


@lru_cache(maxsize=4)
def _load_ecdf(path: str) -> dict:
    from pathlib import Path
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing - produced by step S1_thermal (python src/s1v2_thermal.py)")
    e = V.read_json(p)
    miss = [r for r in ECDF_REFS if r not in e.get("refs", {})]
    miss += [f"{r}.{k}" for r in ECDF_REFS if r in e.get("refs", {}) for k in MEAN_KEYS if k not in e["refs"][r]]
    if miss:
        raise KeyError(f"{p}: references {miss} missing (re-run S1_thermal)")
    return e


def load_ecdf() -> dict:
    """cache/thermal_v3_ecdf.json: {"refs": {ref: {col | "u3_mean" | "u_v2_mean": {"levels", "values", "n"}}},
    "cols", "score_cols", "level_cols", "fallback"}."""
    return _load_ecdf(str(ecdf_path()))


def ecdf_ref(domain: str, split: str) -> str:
    """Reference name: IR_gray -> "IR_gray" (train orig GT modules); IR_pseudo & split "train" -> "IR_pseudo" (train
    AGC-copy GT modules); IR_pseudo & split "test" -> "IR_pseudo_test" (the real pseudo-colour test modules)."""
    if split not in C.SPLIT_NAMES:
        raise ValueError(f"split must be one of {C.SPLIT_NAMES}, got {split!r}")
    if domain == "IR_gray":
        return "IR_gray"
    if domain == "IR_pseudo":
        return "IR_pseudo" if split == "train" else "IR_pseudo_test"
    raise ValueError(f"thermal_v3 levels exist for IR_gray / IR_pseudo only, got domain {domain!r}")


MEAN_KEYS = ("u3_mean", "u_v2_mean")                  # second-stage ECDFs of the two mean-of-levels scores


def build_reference(df: pd.DataFrame) -> dict:
    """Reference of one module population (label-free): thermal_v2.build_ecdf over ecdf_cols() (1451 levels each)
    plus the second-stage ECDFs "u3_mean" / "u_v2_mean" of the mean level of level_cols / of the legacy v2 pair
    among those same modules. The second stage turns the mean of levels back into a LEVEL: u3_raw >= 0.95 is then
    exactly the top 5 % of the reference modules (a plain mean of five levels almost never reaches 0.95: measured
    0.00 % of the test pseudo modules, which would have disabled every `u3 >= g_u` rule downstream)."""
    cols = ecdf_cols()
    ref = TV.build_ecdf(df, cols)
    lev = {c: TV.ecdf_transform(df[c].to_numpy(np.float64), ref[c]) for c in cols}
    means = pd.DataFrame({"u3_mean": np.mean([lev[c] for c in level_cols()], axis=0),
                          "u_v2_mean": np.mean([lev[c] for c in V2_ECDF_COLS], axis=0)})
    ref.update(TV.build_ecdf(means, list(MEAN_KEYS)))
    return ref


def ecdf_levels(df: pd.DataFrame, domain: str, split: str, ecdf: dict | None = None) -> pd.DataFrame:
    """-> columns u3_d99, u3_z95, u3_hot (ECDF levels in [0, 1] of the three `score_cols` v3_d99_n, v3_zknn_d95,
    v3_hot_excess in the reference ecdf_ref(domain, split)), u3_raw = the reference level of the MEAN level of
    `level_cols` (default v2_dself, v2_zknn, v3_zknn_d95, v3_hot_excess, v2_sat_frac), u_v2 = the reference level of
    the mean level of the legacy v2_dself and v2_zknn, u3 = max(u3_raw, u_v2) if ecdf["fallback"][ref] else u3_raw,
    v3_score = u3. Every output is a level in [0, 1] of the reference population (second-stage ECDFs "u3_mean" /
    "u_v2_mean" of build_reference; a reference dict without them yields the plain means).
    Same index as `df`. The column lists are the ones stored in the ECDF file (not the current config)."""
    e = load_ecdf() if ecdf is None else ecdf
    name = ecdf_ref(domain, split)
    try:
        ref = e["refs"][name]
    except KeyError:
        raise KeyError(f"thermal_v3 ECDF has no reference {name!r} (available: {sorted(e.get('refs', {}))})") from None
    sc = list(e.get("score_cols") or score_cols())
    lc = list(e.get("level_cols") or level_cols())
    if len(sc) != 3:
        raise ValueError(f"thermal_v3 ECDF must have exactly 3 score columns, got {sc}")
    need = []
    for c in sc + lc + list(V2_ECDF_COLS):
        if c not in need:
            need.append(c)
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise KeyError(f"ecdf_levels: input lacks columns {miss} (v3 features with legacy=True are required)")
    miss = [c for c in need if c not in ref]
    if miss:
        raise KeyError(f"thermal_v3 ECDF reference {name!r} lacks columns {miss} (re-run S1_thermal)")
    lev = {c: TV.ecdf_transform(df[c].to_numpy(np.float64), ref[c]) for c in need}
    out = pd.DataFrame(index=df.index)
    for c, u in zip(sc, ("u3_d99", "u3_z95", "u3_hot")):
        out[u] = lev[c]
    m3 = np.mean([lev[c] for c in lc], axis=0)
    m2 = np.mean([lev[c] for c in V2_ECDF_COLS], axis=0)
    out["u3_raw"] = TV.ecdf_transform(m3, ref["u3_mean"]) if "u3_mean" in ref else m3
    out["u_v2"] = TV.ecdf_transform(m2, ref["u_v2_mean"]) if "u_v2_mean" in ref else m2
    fb = bool((e.get("fallback") or {}).get(name, False))
    out["u3"] = np.maximum(out["u3_raw"], out["u_v2"]) if fb else out["u3_raw"]
    out["v3_score"] = out["u3"]
    return out
