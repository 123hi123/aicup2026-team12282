# -*- coding: utf-8 -*-
"""Stage 3 tabular physics features (PLAN.md 策略 1.2 / 3 / 5.3): src/thermal_v2 「末端亮點 v2」 + scale-free hot-region
geometry (IR) and relative brightness / highlight features (EO) for every Stage-3 crop row - train GT objects, IR
colormap round-trip twins, EO synthetic-glare modules, OOF candidates and test candidates - computed on ONE module-set
definition, so GT rows, OOF candidate rows and test candidate rows share the same neighbour distribution.

Module set (neighbours of the k-NN / global robust z's, the median-of-P99 hot reference and the EO image medians)
------------------------------------------------------------------------------------------------------------------
Base set B(image) = the image's Stage-2 candidates (OOF candidates for train images, test candidates for test images):
  1. eligible = f_vote_fold >= v2.min_vote (0.25) and f_fold_frac >= v2.min_fold_frac (0.5) and
     mask_frac >= v2.min_mask_frac (0.5)   [none eligible -> all]
     The vote is expressed PER FOLD MODEL (stage2_candidates: f_vote_fold = mean vote n_src_g / 4 of the fold models
     that see the module, f_fold_frac = fraction of the image's fold models that see it), so the rule means the same
     on OOF (one model: f_fold_frac = 1, f_vote_fold = f_vote >= 1/4 -> every candidate of that model) and on test
     (5 models: a module that the majority of the fold models would put into their own B).  The pooled f_vote over
     20 test sources would require >= 5 sources on test while never filtering on OOF.  Tables without the two
     columns (older Stage 2) fall back to f_vote / 1.0.
  2. greedy NMS in the order (f_vote desc, max(f_max_panel, f_max_anom) desc, cand_id asc): a candidate whose IoU with
     an already kept one is > v2.nms_iou (0.3) is dropped.
  (eligibility is applied BEFORE the NMS so a junk box cannot suppress a real module and then be filtered away.)
Row set V(row) = B with the row's own quad t swapped in:
  'base'        t is a member of B (candidate rows that survived)                         -> V = B
  'replace'     t overlaps a member b* of B with IoU > v2.replace_iou (0.3), b* = max IoU -> V = B - {b*} + {t}
                (GT rows: b* is the detector's version of the same module; suppressed candidates: the box that
                suppressed it - otherwise a near-copy of the module would be its own nearest neighbour)
  'add'         no such member (detector missed the module, isolated false box)          -> V = B + {t}
  'gt_fallback' train image without any Stage-2 candidate: B = its GT quads (the stage1b definition), GT rows 'base'.
So a GT row sees exactly the neighbours a perfectly localised candidate of the same module sees.  The same B is used
for every crop set of an image (gt, rt, glare, oof), and the round-trip / glare rows are evaluated on their own
re-rendered image (round-tripped gray / glare-painted RAW EO), i.e. the features follow the pixel domain of the crop.

Computation: exact thermal_v2 semantics, one pass per image
-----------------------------------------------------------
thermal_v2.ir_module_features / eo_module_features evaluate per-module statistics (pass 1: inset polygon, exact pixel
set, TopK peak, P50, P99, saturation, rectified intensity; EO mean / std L, highlight fraction) and set-level ones
(median-of-P99 hot reference -> hot threshold -> hot-area fraction + hot-blob geometry; k-NN / global robust z's; EO
image medians).  IRImage / EOImage cache pass 1 per distinct quad and evaluate the set-level part per row with
thermal_v2's own helpers, so an image with N rows costs ~N module passes instead of N full-image feature calls.
Verification (v2.verify, default on): for every image all members of B are evaluated with V = B through the same code
path and compared column by column with thermal_v2.{ir,eo}_module_features(B) (|diff| <= v2.verify_tol); a mismatch
raises (thermal_v2 changed underneath).

Torch-free; safe inside spawn'ed multiprocessing workers.
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

import common as C
import thermal_v2 as TV

FEAT_COLS = {"IR": list(TV.FEATURE_COLS_IR), "EO": list(TV.FEATURE_COLS_EO)}
ALL_FEAT_COLS = FEAT_COLS["IR"] + FEAT_COLS["EO"]
# diagnostics stored next to the features (not model inputs): absolute levels / thresholds / EO denominators
AUX_COLS = {"IR": ["v2_peak", "v2_p50", "tv_hot_thr"], "EO": ["tv_eo_mean_L", "tv_eo_std_L", "tv_eo_den"]}
SET_COLS = ["tv_mode", "tv_n_set", "tv_rep_iou"]
# columns compared against the library on the base set
_VERIFY = {"IR": FEAT_COLS["IR"] + ["v2_peak", "v2_p50", "inset_px"],
           "EO": FEAT_COLS["EO"] + ["inset_px"]}
_LIB_AUX = {"tv_hot_thr": "diag_hot_thr", "tv_eo_mean_L": "diag_eo_mean_L", "tv_eo_std_L": "diag_eo_std_L"}

V2_DEFAULTS = {"min_vote": 0.25, "min_fold_frac": 0.5, "min_mask_frac": 0.5, "nms_iou": 0.3, "replace_iou": 0.3,
               "verify": True, "verify_tol": 1e-6}


# ============================================================================ module sets
def _iou(a, b) -> float:
    if a.is_empty or b.is_empty:
        return 0.0
    inter = a.intersection(b).area
    u = a.area + b.area - inter
    return float(inter / u) if u > 0 else 0.0


def base_set(quads: list, f_vote, conf, mask_frac, cand_id, c: dict, vote_fold=None, fold_frac=None) -> tuple:
    """Indices (into `quads`, in NMS order) of the de-duplicated module set B + 'filtered'|'all' (eligibility used).
    Eligibility uses the fold-comparable vote (vote_fold, fold_frac; None -> f_vote, 1.0), the NMS order the pooled
    f_vote."""
    from shapely import STRtree
    n = len(quads)
    if n == 0:
        return [], "none"
    f_vote, conf, mask_frac = (np.asarray(x, np.float64) for x in (f_vote, conf, mask_frac))
    vote_fold = f_vote if vote_fold is None else np.asarray(vote_fold, np.float64)
    fold_frac = np.ones(n) if fold_frac is None else np.asarray(fold_frac, np.float64)
    cand_id = np.asarray(cand_id, np.int64)
    elig = np.nonzero((vote_fold >= float(c["min_vote"])) & (fold_frac >= float(c.get("min_fold_frac", 0.5)) - 1e-9)
                      & (mask_frac >= float(c["min_mask_frac"])))[0]
    how = "filtered"
    if len(elig) == 0:
        elig, how = np.arange(n), "all"
    order = sorted(elig.tolist(), key=lambda i: (-f_vote[i], -conf[i], int(cand_id[i])))
    polys = [C.to_shapely(quads[i]) for i in order]
    tree = STRtree(polys)
    thr = float(c["nms_iou"])
    dead = np.zeros(len(order), bool)
    keep = []
    for a in range(len(order)):
        if dead[a]:
            continue
        keep.append(order[a])
        for b in tree.query(polys[a], predicate="intersects"):
            b = int(b)
            if b > a and not dead[b] and _iou(polys[a], polys[b]) > thr:
                dead[b] = True
    return keep, how


class _Assigner:
    """Max-IoU member of B for an arbitrary quad (STRtree over B)."""

    def __init__(self, base_quads: list):
        from shapely import STRtree
        self.polys = [C.to_shapely(q) for q in base_quads]
        self.tree = STRtree(self.polys) if self.polys else None

    def best(self, quad) -> tuple:
        if self.tree is None:
            return -1, 0.0
        g = C.to_shapely(quad)
        best, bi = 0.0, -1
        for j in self.tree.query(g, predicate="intersects"):
            v = _iou(g, self.polys[int(j)])
            if v > best:
                best, bi = v, int(j)
        return bi, best


# ============================================================================ per-image feature engines
def _knn_z0(x: np.ndarray, cen: np.ndarray, k: int, floor: float) -> float:
    """thermal_v2.knn_robust_z(x, cen, k, floor)[0] (entry 0 vs its k nearest others, ties at the k-th distance
    included) without the O(n^2) distance matrix."""
    n = len(x)
    if n <= 1:
        return 0.0
    kk = int(min(k, n - 1))
    d = np.linalg.norm(cen[1:] - cen[0], axis=1)
    dk = np.partition(d, kk - 1)[kk - 1]
    nb = x[1:][d <= dk * (1.0 + 1e-9) + 1e-9]
    mad, med = TV._mad(nb)
    return float((x[0] - med) / max(mad, floor))


class IRImage:
    """thermal_v2.ir_module_features split into a cached per-module pass and a per-set evaluation."""

    def __init__(self, gray: np.ndarray, mask, params=None):
        p = TV._p(params)
        if p["hot_ref"] not in ("modmed_p99", "img_p99", "halfmax"):
            raise NotImplementedError(f"hot_ref {p['hot_ref']!r} is not supported by stage3_v2.IRImage")
        I = np.asarray(gray)
        if I.ndim == 3:
            I = I[..., 0]
        if I.dtype != np.uint8:
            I = np.clip(np.rint(I), 0, 255).astype(np.uint8)
        self.I, self.p = I, p
        self.mask = (I > C.BLACK_THR) if mask is None else np.asarray(mask, dtype=bool)
        vm = I[self.mask]
        if vm.size:
            img_p99, p25, p75 = (float(v) for v in np.percentile(vm, [p["hot_img_q"], 25, 75]))
        else:
            img_p99, p25, p75 = 255.0, 0.0, 0.0
        self.img_p99 = img_p99
        self.img_iqr = max(p75 - p25, float(p["iqr_floor"]))
        self.I32 = I.astype(np.float32)

    def module(self, pts) -> dict:
        p, I = self.p, self.I
        H, W = I.shape
        poly0 = TV._poly_pts(pts)
        short, long_ = TV.module_sides(poly0)
        poly, d_used = TV.inset_polygon(poly0, TV.inset_for(short, p))
        (y0, y1, x0, x1), sel, _ = TV.module_pixels((H, W), self.mask, poly, p["shift_bits"])
        v = I[y0:y1, x0:x1][sel].astype(np.float32)
        peak = TV._topk_mean(v, p["topk_frac"], p["topk_min"])
        p50 = float(np.median(v))
        R = TV.rectified_hot(self.I32, poly, 0.0, p)[0] if len(poly) >= 3 else None
        return {"v": v, "peak": peak, "p50": p50, "dself": peak - p50, "p99": float(np.percentile(v, 99.0)),
                "sat": float((v >= p["sat_level"]).mean()), "short": short, "inset": d_used,
                "cen": np.asarray(TV._centroid(poly0), np.float64), "R": R}

    def evaluate(self, t: dict, others: list) -> dict:
        """Features of module t inside the set V = [t] + others (thermal_v2 semantics)."""
        p = self.p
        V = [t] + list(others)
        if p["hot_ref"] == "modmed_p99":
            ref = float(np.median([m["p99"] for m in V]))
        elif p["hot_ref"] == "img_p99":
            ref = self.img_p99
        else:                                                         # halfmax
            ref = t["p50"] + 0.5 * t["dself"]
        thr = float(min(max(ref, t["p50"] + p["hot_rise"]), p["hot_cap"]))
        g = TV.hot_geometry(t["R"] > thr if t["R"] is not None else np.zeros((1, 1), bool), p)
        low = t["short"] < p["low_res_px"]
        out = {"inset_px": t["inset"], "v2_peak": t["peak"], "v2_p50": t["p50"], "v2_dself": t["dself"],
               "v2_dself_n": t["dself"] / self.img_iqr, "v2_sat_frac": t["sat"],
               "geo_hot_area_frac": float((t["v"] > thr).mean()), "low_res_flag": int(low), "tv_hot_thr": thr}
        for c in TV.SHAPE_COLS[:4]:
            out[c] = 0 if low else g[c]
        out["geo_n_blobs_norm"] = min(out["geo_n_blobs"], p["blob_cap"]) / float(p["blob_cap"])
        peaks = np.array([m["peak"] for m in V], np.float64)
        dselfs = np.array([m["dself"] for m in V], np.float64)
        cen = np.stack([m["cen"] for m in V])
        k, fl = int(p["knn_k"]), float(p["mad_floor"])
        out["v2_zknn"] = _knn_z0(peaks, cen, k, fl)
        out["v2_zknn_dself"] = _knn_z0(dselfs, cen, k, fl)
        out["v2_zglob"] = float(TV.robust_z(peaks, fl)[0])
        out["v2_zglob_dself"] = float(TV.robust_z(dselfs, fl)[0])
        return out

    def library(self, quads: list) -> pd.DataFrame:
        return TV.ir_module_features(self.I, quads, self.mask, self.p)


class EOImage:
    """thermal_v2.eo_module_features (RAW EO, LAB L 0..100) split into per-module and per-set parts."""

    def __init__(self, rgb: np.ndarray, mask, params=None):
        self.p = TV._p(params)
        self.rgb = rgb
        self.mask = (rgb.max(axis=2) > C.BLACK_THR) if mask is None else np.asarray(mask, dtype=bool)
        self.L = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32) * np.float32(100.0 / 255.0)

    def module(self, pts) -> dict:
        p = self.p
        H, W = self.L.shape
        poly0 = TV._poly_pts(pts)
        short, _ = TV.module_sides(poly0)
        poly, d_used = TV.inset_polygon(poly0, TV.inset_for(short, p))
        (y0, y1, x0, x1), sel, _ = TV.module_pixels((H, W), self.mask, poly, p["shift_bits"])
        v = self.L[y0:y1, x0:x1][sel]
        return {"mean": float(v.mean()), "std": float(v.std()), "hl": float((v >= p["eo_highlight_L"]).mean()),
                "inset": d_used}

    def evaluate(self, t: dict, others: list) -> dict:
        V = [t] + list(others)
        mL = np.array([m["mean"] for m in V], np.float64)
        mad, med = TV._mad(mL)
        den = max(mad, float(self.p["eo_mad_floor"]))
        return {"inset_px": t["inset"], "eo_rel_L": float(mL[0] - med), "eo_rel_L_z": float((mL[0] - med) / den),
                "eo_rel_contrast": float(t["std"] - float(np.median([m["std"] for m in V]))),
                "eo_highlight_frac": t["hl"], "tv_eo_mean_L": t["mean"], "tv_eo_std_L": t["std"], "tv_eo_den": den}

    def library(self, quads: list) -> pd.DataFrame:
        return TV.eo_module_features(self.rgb, quads, self.mask, self.p)


# ============================================================================ per-image driver
def image_rows(mod: str, img: np.ndarray, mask: np.ndarray, base_quads: list, targets: list, c: dict,
               base_kind: str = "cand", params=None) -> list:
    """Features of every target of one image.

    img: IR inverted gray (uint8 HxW) | EO RAW rgb; base_quads: B in NMS order; targets: dicts with 'quad' and
    'self_pos' (index of the target inside B, or -1).  -> list of dicts (FEAT_COLS[mod] + AUX_COLS[mod] + SET_COLS)."""
    eng = IRImage(img, mask, params) if mod == "IR" else EOImage(img, mask, params)
    bm = [eng.module(q) for q in base_quads]
    nB = len(bm)
    base_vals = [eng.evaluate(bm[i], bm[:i] + bm[i + 1:]) for i in range(nB)]
    if c.get("verify", True) and nB:
        _verify(mod, eng.library(base_quads), base_vals, float(c.get("verify_tol", 1e-6)))
    asg = _Assigner(base_quads)
    rep_thr = float(c["replace_iou"])
    keep = FEAT_COLS[mod] + AUX_COLS[mod]
    out = []
    for t in targets:
        sp = int(t.get("self_pos", -1))
        if sp >= 0:
            vals, mode, n_set, iou = base_vals[sp], ("gt_fallback" if base_kind == "gt_fallback" else "base"), nB, 1.0
        else:
            j, iou = asg.best(t["quad"])
            rep = j >= 0 and iou > rep_thr
            others = [bm[i] for i in range(nB) if not (rep and i == j)]
            vals = eng.evaluate(eng.module(t["quad"]), others)
            mode, n_set = ("replace" if rep else "add"), len(others) + 1
        row = {k: vals[k] for k in keep if k in vals}
        row.update(tv_mode=mode, tv_n_set=int(n_set), tv_rep_iou=float(iou))
        out.append(row)
    return out


def _verify(mod: str, lib: pd.DataFrame, vals: list, tol: float):
    cols = _VERIFY[mod] + [k for k in _LIB_AUX if k in vals[0]]
    mine = pd.DataFrame(vals)
    for col in cols:
        a = mine[col].to_numpy(np.float64)
        b = lib[_LIB_AUX.get(col, col)].to_numpy(np.float64)
        bad = ~(np.isclose(a, b, rtol=tol, atol=tol) | (np.isnan(a) & np.isnan(b)))
        if bad.any():
            i = int(np.nonzero(bad)[0][0])
            raise RuntimeError(f"stage3_v2 {mod} feature {col!r} differs from thermal_v2 on the base set "
                               f"(module {i}: {a[i]!r} vs library {b[i]!r}, {int(bad.sum())}/{len(a)} modules) - "
                               "thermal_v2 changed; update stage3_v2.IRImage/EOImage")


# ============================================================================ helpers for callers
def cand_arrays(cdf: pd.DataFrame) -> dict:
    """Per-image candidate arrays used by base_set (quads ordered like stage3_crops.cand_frame)."""
    need = ["cand_id", "poly", "f_vote", "mask_frac"]
    miss = [c for c in need if c not in cdf.columns]
    if miss:
        raise KeyError(f"candidates table lacks {miss} (SCHEMAS.md stage 2)")
    conf = np.zeros(len(cdf))
    for c in ("f_max_panel", "f_max_anom"):
        if c in cdf.columns:
            conf = np.maximum(conf, cdf[c].fillna(0).to_numpy(np.float64))
    vote = cdf["f_vote"].fillna(0).to_numpy(np.float64)
    vote_fold = cdf["f_vote_fold"].fillna(0).to_numpy(np.float64) if "f_vote_fold" in cdf.columns else vote
    fold_frac = cdf["f_fold_frac"].fillna(0).to_numpy(np.float64) if "f_fold_frac" in cdf.columns else np.ones(len(cdf))
    return {"quads": [C.order_quad(C.poly_from_json(p)).tolist() for p in cdf["poly"]],
            "f_vote": vote.tolist(), "vote_fold": vote_fold.tolist(), "fold_frac": fold_frac.tolist(),
            "mask_frac": cdf["mask_frac"].fillna(0).to_numpy(np.float64).tolist(),
            "conf": conf.tolist(), "cand_id": cdf["cand_id"].to_numpy(np.int64).tolist()}


def resolve_base(cands: dict | None, gt_quads: list | None, c: dict) -> tuple:
    """-> (base quads list, base cand_ids list (or gt indices for the fallback), base_kind, eligibility used)."""
    if cands and len(cands["quads"]):
        keep, how = base_set(cands["quads"], cands["f_vote"], cands["conf"], cands["mask_frac"], cands["cand_id"], c,
                             cands.get("vote_fold"), cands.get("fold_frac"))
        return [np.asarray(cands["quads"][i], np.float64) for i in keep], [int(cands["cand_id"][i]) for i in keep], \
            "cand", how
    if gt_quads:
        return [np.asarray(q, np.float64) for q in gt_quads], list(range(len(gt_quads))), "gt_fallback", "gt"
    return [], [], "none", "none"


def v2_score(df: pd.DataFrame) -> np.ndarray:
    """thermal_v2.v2_score with the label-free train-GT reference ECDF (cache/thermal_v2_ecdf.json)."""
    if not len(df):
        return np.zeros(0)
    return TV.v2_score(df)


def empty_frame(mod: str) -> pd.DataFrame:
    cols = FEAT_COLS[mod] + AUX_COLS[mod]
    return pd.DataFrame({**{c: pd.Series(dtype="float64") for c in cols},
                         "tv_mode": pd.Series(dtype="object"), "tv_n_set": pd.Series(dtype="int64"),
                         "tv_rep_iou": pd.Series(dtype="float64")})


__all__ = ["FEAT_COLS", "ALL_FEAT_COLS", "AUX_COLS", "SET_COLS", "V2_DEFAULTS", "base_set", "image_rows",
           "cand_arrays", "resolve_base", "v2_score", "IRImage", "EOImage"]
