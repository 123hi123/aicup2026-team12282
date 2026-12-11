# -*- coding: utf-8 -*-
"""Stage 4 / step S4_features (WP-F, SCHEMAS_V2.md sections 8.1 - 8.2): per-instance feature table of the IR cause
classifier, the cross-modal evidence and the exact v1 VLM prompt inputs (`vp_*`).

    python src/s4v2_features.py [--kinds oof,test] [--force] [--workers N]

Resumable: a table is kept only while its input signature (the Stage-2/3 tables, the strict folds, the stage4 pool /
features / xmodal config) is unchanged - the driver never passes --force to Stage 4, so a re-run after an upstream
stage was redone must rebuild by itself.

Rows (IR only; EO reasons are inherited from plan_v1):
    OOF  source='gt'    every train hotspot GT object, once per view (orig, agc)
    OOF  source='cand'  every OOF IR candidate of the pool (both views), cause = GT cause when gt_iou >= cand_min_iou
    test source='cand'  every test IR candidate of the pool (view orig)
Pool (union gate, 8.1): max(f_anom_seg, f_anom_obb, f_anom_obbg, f_max_anom) >= pool.t_det  OR  p_anom >=
    pool.t_p_anom  OR  rank of v3_score within (key, view) <= pool.rank_max   -> pool_reason = det|cls|rank ('+').
Columns: ID_COLS + view, domain, label, poly, cause, gt_iou, fold, pool_reason, vlm_priority, filled, fill_id +
    s3_<cid>, p_anom*, p_vis*, p_tab*, emb_*, ctx_*   Stage-3 v3 outputs of the row (crop_cls_probs)
    v3_*, g3_*, u3*, u_v2                             thermal_v3 features / levels (classifier inputs: FEATURE_COLS_V3
                                                      + the levels; AUX / LEGACY columns are stored, never model inputs)
    g_*                                               v1 quad_geom + g_rel_area (context) + g_fg_frac
    i_*, pair_*, pc_*                                 v1 ImageContext of the row's VIEW (one context per view: v2
                                                      cand_id is unique only within (key, view))
    pair_eo_crack_p, xm_e, xm_e_mod                   cross-modal evidence (8.2): max EO p_anom of the paired EO image
    vp_*                                              the inputs v1 stage4_vlm.prompt_text / Builder read, computed
                                                      with the v1 definitions (thermal_v2 on v1 cache/ir_gray with the
                                                      stage-3 module-set rule, thermal_descriptor on v1
                                                      cache/ir_thermal_norm) for view-orig rows; prompt-only columns
Rows asked for later by S5_fill (candidates outside the pool, polygons without candidate) are built by
`build_fill_rows` with the same code path (thermal_v3 of a polygon: the image's module set with the polygon swapped
in). CPU only.
"""
from __future__ import annotations

import v2common as V  # noqa: I001  (first project import, rule R2)

import argparse
import hashlib
import json
import sys
from functools import lru_cache

import cv2
import numpy as np
import pandas as pd

import s4v2_common as S  # noqa: E402
import thermal_v3 as T3  # noqa: E402

import reasonbank as rb  # noqa: E402  (v1)
import stage3_v2 as V2  # noqa: E402  (v1 module-set rule: resolve_base, image_rows)
import stage4_features as SF  # noqa: E402  (v1 primitives)

C = V.C

V1_CAND_COLS = ["key", "cand_id", "poly", "f_vote", "f_vote_fold", "f_fold_frac", "mask_frac", "f_panel_seg",
                "f_panel_obb", "f_anom_seg", "f_anom_obb", "f_max_panel", "f_max_anom"]
_V1_CAND_ZERO = ("f_panel_seg", "f_panel_obb", "f_anom_seg", "f_anom_obb")     # read by v1 module_score
DET_COLS = ("f_anom_seg", "f_anom_obb", "f_anom_obbg", "f_max_anom")
P_COLS = ["p_anom", "p_anom_convnext", "p_anom_swin", "p_vis", "p_tab", "p_anom_cal", "p_vis_cal", "p_tab_cal"]
LEVELS = [c for c in T3.LEVEL_COLS if c != "v3_score"]                          # u3_d99 u3_z95 u3_hot u3_raw u_v2 u3
V3_STORE = list(T3.FEATURE_COLS_V3) + list(T3.AUX_COLS_V3) + list(T3.LEGACY_COLS) + list(T3.LEVEL_COLS)
# v1 prompt inputs (prefix vp_ in the table; g_log_area is read by Builder.noisy in retrain mode)
VP_V2 = ["v2_dself", "v2_zknn", "v2_zglob", "v2_sat_frac", "low_res_flag", "geo_hot_area_frac", "geo_axis_ratio",
         "geo_through_long", "geo_through_short", "geo_n_blobs_norm"]
VP_COLS = (["n_mod_text", "i_n_mod", "g_rel_area", "g_aspect", "g_cx", "g_cy", "g_log_area"] + VP_V2
           + ["t_base", "t_hot_cells", "x_ir_pseudo", "pair_max_p", "pair_n_mod", "pair_eo_absz_max",
              "pair_eo_highlight_max"])
# classifier inputs: SF.feature_columns-style prefix selection (8.2)
FEAT_PRE = ("s3_", "p_anom", "p_vis", "p_tab", "emb_", "ctx_", "g_", "i_", "pc_", "pair_", "g3_", "u3", "u_v2")
FEAT_NEVER = set(T3.AUX_COLS_V3) | set(T3.LEGACY_COLS) | {"v3_score", "pair_eo_crack_p"}
HEAD_COLS = S.ID_COLS + ["view", "domain", "label", "poly", "cause", "gt_iou", "fold", "pool_reason", "vlm_priority",
                         "filled", "fill_id"]


# ============================================================================= upstream tables
@lru_cache(maxsize=2)
def load_upstream(kind: str) -> tuple:
    """(candidates, crop_cls_probs) of the run tree for kind 'oof' | 'test' (treat as read-only)."""
    cand = V.load_df(V.tbl(kind, "candidates"))
    crop = V.load_df(V.tbl(kind, "crop_cls_probs"))
    for name, df, need in (("candidates", cand, ["key", "mod", "stem", "split", "view", "cand_id", "poly"]),
                           ("crop_cls_probs", crop, ["key", "mod", "source", "view", "cand_id", "gt_idx", "p_anom"])):
        miss = [c for c in need if c not in df.columns]
        if miss:
            raise KeyError(f"{V.tbl(kind, name)} lacks columns {miss} (SCHEMAS_V2.md sections 6.3 / 7.5)")
    return cand, crop


def v1_view(cand: pd.DataFrame) -> pd.DataFrame:
    """The v1 column names ImageContext / module_score / cand_arrays read (`poly` = the consensus quad)."""
    miss = [c for c in ("key", "cand_id", "poly", "f_vote", "mask_frac") if c not in cand.columns]
    if miss:
        raise KeyError(f"candidates table lacks {miss} (SCHEMAS_V2.md section 6.3)")
    out = cand[[c for c in V1_CAND_COLS if c in cand.columns]].copy()
    for c in _V1_CAND_ZERO:
        if c not in out.columns:
            out[c] = 0.0
    return out


def context_from(cand: pd.DataFrame, crop: pd.DataFrame, view: str, keys=None) -> "SF.ImageContext":
    """v1 ImageContext of ONE view: the IR candidates of `view` + all EO candidates (always orig), restricted to
    `keys` (None = all). The paired-EO relative-brightness maxima (pair_eo_absz_max / pair_eo_highlight_max) come
    from the inherited EO rows of crop_cls_probs."""
    if view not in V.VIEWS:
        raise ValueError(f"view must be one of {V.VIEWS}, got {view!r}")
    cm = (cand["mod"] == "EO") | ((cand["mod"] == "IR") & (cand["view"] == view))
    rm = (crop["source"] == "cand") & ((crop["mod"] == "EO") | ((crop["mod"] == "IR") & (crop["view"] == view)))
    if keys is not None:
        keys = set(keys)
        cm &= cand["key"].isin(keys)
        rm &= crop["key"].isin(keys)
    c = cand[cm]
    cr = crop[rm]
    for name, df in (("candidates", c), ("crop_cls_probs", cr)):
        dup = int(df.duplicated(["key", "cand_id"]).sum())
        if dup:
            raise ValueError(f"{name}: {dup} duplicated (key, cand_id) inside view {view!r} - cand_id must be unique "
                             f"within (key, view) (SCHEMAS_V2.md section 3)")
    cc = cr[["key", "source", "cand_id", "p_anom"]].copy()
    cc["cause_probs"] = cr["cause_probs"] if "cause_probs" in cr.columns else None
    ic = SF.ImageContext(v1_view(c), cc)
    eo = cr[cr["mod"] == "EO"]
    cols = SF.V2_ALL + ["v2_score"]
    v2c = pd.concat([eo[["key", "cand_id"]].reset_index(drop=True),
                     eo.reindex(columns=cols).reset_index(drop=True).astype(np.float64)], axis=1)
    ic.attach_v2(v2c)
    return ic


def image_context(view: str, kind: str, keys=None) -> "SF.ImageContext":
    """ImageContext(v1_view(cand_v), crop_v) of one view built from the run's tables (section 8.2)."""
    cand, crop = load_upstream(kind)
    return context_from(cand, crop, view, keys)


# ============================================================================= pool (section 8.1)
def v3_rank(df: pd.DataFrame) -> pd.Series:
    """1-based rank of v3_score within (key, view), descending; ties by cand_id; NaN scores are unranked (inf)."""
    out = pd.Series(np.inf, index=df.index, dtype=np.float64)
    if "v3_score" not in df.columns or df.empty:
        return out
    grp = [c for c in ("key", "view") if c in df.columns]
    d = df[df["v3_score"].notna()]
    if d.empty:
        return out
    by = grp + ["v3_score"] + (["cand_id"] if "cand_id" in d.columns else [])
    asc = [True] * len(grp) + [False] + ([True] if "cand_id" in d.columns else [])
    d = d.sort_values(by, ascending=asc, kind="stable")
    rk = (d.groupby(grp, sort=False).cumcount() + 1) if grp else pd.Series(np.arange(1, len(d) + 1), index=d.index)
    out.loc[d.index] = rk.astype(np.float64)
    return out


def pool_reasons(df: pd.DataFrame, cfg: dict | None = None) -> pd.Series:
    """'' (not in the pool) or the fired conditions joined with '+': det | cls | rank. `df` = IR candidate rows with
    the detector supports, p_anom and v3_score (missing columns never fire)."""
    p = S.p4("pool") if cfg is None else cfg
    n = len(df)
    dc = [c for c in DET_COLS if c in df.columns]
    det = (df[dc].fillna(0.0).max(axis=1).to_numpy(np.float64) >= float(p["t_det"])) if dc else np.zeros(n, bool)
    cls = (df["p_anom"].fillna(0.0).to_numpy(np.float64) >= float(p["t_p_anom"])) if "p_anom" in df.columns \
        else np.zeros(n, bool)
    rank = v3_rank(df).to_numpy() <= float(p["rank_max"])
    out = ["+".join(t for t, f in (("det", a), ("cls", b), ("rank", c)) if f) for a, b, c in zip(det, cls, rank)]
    return pd.Series(out, index=df.index, dtype=object)


def pool_mask(df: pd.DataFrame, cfg: dict | None = None) -> pd.Series:
    """bool Series: the union gate of section 8.1."""
    return pool_reasons(df, cfg) != ""


def vlm_priority(df: pd.DataFrame, cfg: dict | None = None) -> np.ndarray:
    """max(f_max_anom, p_anom_cal, p_vis_cal, u3 if rank <= pool.rank_max and v3_d95_n >= 0.5 else 0)."""
    p = S.p4("pool") if cfg is None else cfg

    def col(c):
        return df[c].fillna(0.0).to_numpy(np.float64) if c in df.columns else np.zeros(len(df))
    ok = (v3_rank(df).to_numpy() <= float(p["rank_max"])) & (col("v3_d95_n") >= 0.5)
    return np.max(np.stack([col("f_max_anom"), col("p_anom_cal"), col("p_vis_cal"), np.where(ok, col("u3"), 0.0)]),
                  axis=0)


# ============================================================================= instances
def _quad(poly) -> np.ndarray:
    q = C.poly_from_json(poly) if isinstance(poly, str) else np.asarray(poly, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64).reshape(-1, 2)
    return C.order_quad(q) if len(q) == 4 else C.quad_from_points(q)


def instances(kind: str, cand: pd.DataFrame, crop: pd.DataFrame) -> pd.DataFrame:
    """Stage-4 rows of a kind (module docstring) with the non-feature columns."""
    pool = S.p4("pool")
    min_iou = float(S.p4("clf")["cand_min_iou"])
    ids = S.cids()
    ir = cand[cand["mod"] == S.MOD]
    cr = crop[(crop["mod"] == S.MOD) & (crop["source"] == "cand")]
    add = [c for c in ("p_anom", "p_anom_cal", "p_vis_cal", "v3_score", "u3", "v3_d95_n") if c in cr.columns]
    m = ir.merge(cr[["key", "view", "cand_id"] + add], on=["key", "view", "cand_id"], how="left")
    m["pool_reason"] = pool_reasons(m, pool).to_numpy()
    m["vlm_priority"] = vlm_priority(m, pool)
    m = m[m["pool_reason"] != ""]
    rows = pd.DataFrame({"key": m["key"].to_numpy(), "split": m["split"].to_numpy(), "mod": S.MOD,
                         "stem": m["stem"].to_numpy(), "source": "cand", "cand_id": m["cand_id"].to_numpy(np.int64),
                         "gt_idx": -1, "view": m["view"].to_numpy(), "label": S.LABEL, "poly": m["poly"].to_numpy(),
                         "pool_reason": m["pool_reason"].to_numpy(), "vlm_priority": m["vlm_priority"].to_numpy()})
    rows["cause"] = None
    rows["gt_iou"] = np.nan
    if kind == "oof":
        miss = [c for c in ("gt_iou", "gt_label", "gt_cause") if c not in m.columns]
        if miss:
            raise KeyError(f"oof candidates lack {miss} (SCHEMAS_V2.md section 6.3)")
        giou = m["gt_iou"].fillna(0.0).to_numpy(np.float64)
        ok = (m["gt_label"].to_numpy() == S.LABEL) & (giou >= min_iou)
        rows["gt_iou"] = giou
        rows["cause"] = [c if (o and isinstance(c, str) and c in ids) else None
                         for c, o in zip(m["gt_cause"].to_numpy(), ok)]
        gtc = crop[(crop["mod"] == S.MOD) & (crop["source"] == "gt")]
        views_of: dict = {}
        for k, v in zip(gtc["key"], gtc["view"]):
            views_of.setdefault(k, set()).add(v)
        stems_up = set(crop.loc[crop["mod"] == S.MOD, "stem"])
        g_rows = []
        for key, objs in S.hotspot_gt().items():
            split, _, stem = C.parse_key(key)
            if stem not in stems_up:
                continue
            for view in sorted(views_of.get(key) or {"orig"}, key=V.VIEWS.index):
                for gi, q, cause, _ in objs:
                    g_rows.append({"key": key, "split": split, "mod": S.MOD, "stem": stem, "source": "gt",
                                   "cand_id": -1, "gt_idx": int(gi), "view": view, "label": S.LABEL,
                                   "poly": C.poly_to_json(q), "pool_reason": "gt", "vlm_priority": 0.0,
                                   "cause": cause, "gt_iou": 1.0})
        if g_rows:
            rows = pd.concat([rows, pd.DataFrame(g_rows)], ignore_index=True)
    return _finish_instances(rows)


def _finish_instances(rows: pd.DataFrame) -> pd.DataFrame:
    rows = S.with_fill_cols(rows)
    fo = V.fold_of() if (rows["split"] == "train").any() else {}
    rows["fold"] = np.array([int(fo[s]) if sp == "train" else -1 for s, sp in zip(rows["stem"], rows["split"])],
                            dtype=np.int64).reshape(-1)
    dom = {(k, v): V.domain_of(k, v) for k, v in set(zip(rows["key"], rows["view"]))}
    rows["domain"] = [dom[(k, v)] for k, v in zip(rows["key"], rows["view"])]
    rows["cause"] = rows["cause"].astype(object).where(rows["cause"].notna(), None)
    for c in ("cand_id", "gt_idx"):
        rows[c] = rows[c].astype(np.int64)
    return rows.reset_index(drop=True)


# ============================================================================= per-image worker
def v1_rise(split: str, stem: str) -> np.ndarray:
    """Channel 1 (relative rise) of the READ-ONLY v1 cache/ir_thermal_norm image - the input of the v1
    thermal_descriptor behind the prompt's t_base / t_hot_cells. Fails loudly (R6)."""
    p = V.V1_CACHE / "ir_thermal_norm" / split / f"{stem}.png"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing (v1 Stage-1 cache ir_thermal_norm; v2 never falls back to the raw image)")
    im = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if im is None or im.ndim != 3:
        raise FileNotFoundError(f"{p} exists but cannot be decoded as a 3-channel image")
    return im[..., 1]


def _bbox(mask: np.ndarray) -> list:
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    if w <= 0 or h <= 0:
        return [0.0, 0.0, float(mask.shape[1]), float(mask.shape[0])]
    return [float(x), float(y), float(x + w), float(y + h)]


def swap_in(base: list, quad: np.ndarray, replace_iou: float) -> tuple:
    """Module set of a polygon: the base set with the polygon swapped in (stage-3 rule: it replaces its max-IoU
    member when IoU > replace_iou, else it is added). -> (quads, position of the polygon, mode, n_set)."""
    best, bi = 0.0, -1
    for j, b in enumerate(base):
        v = C.poly_iou(quad, b)
        if v > best:
            best, bi = v, j
    if bi >= 0 and best > replace_iou:
        quads = [np.asarray(q, np.float64) for j, q in enumerate(base) if j != bi] + [quad]
        return quads, len(quads) - 1, "replace", len(quads)
    quads = [np.asarray(q, np.float64) for q in base] + [quad]
    return quads, len(quads) - 1, "add", len(quads)


def _image_job(task: dict) -> dict:
    """One (split, stem, view): g_fg_frac of every row; the v1 prompt numbers (thermal_v2 with the stage-3 module-set
    rule on v1 ir_gray + thermal_descriptor on v1 ir_thermal_norm) of the `vp` rows; thermal_v3 of the `fill`
    polygons; the foreground bounding boxes of both modalities when `bbox`."""
    cv2.setNumThreads(1)
    split, stem, view = task["split"], task["stem"], task["view"]
    mask = V.load_mask(split, S.MOD, stem)
    fg = mask.astype(np.uint8)
    rows: dict = {}
    for rid, q in task["items"]:
        qm = np.zeros_like(fg)
        cv2.fillPoly(qm, [np.round(np.asarray(q, np.float64)).astype(np.int32)], 1)
        n = int(qm.sum())
        rows[rid] = {"g_fg_frac": float((qm & fg).sum() / n) if n else 0.0}
    quad_of = {rid: np.asarray(q, np.float64) for rid, q in task["items"]}
    if task["vp"]:
        gray = V.load_ir("gray", split, stem)
        rise = v1_rise(split, stem)
        c2 = task["v2c"]
        base_q, _, kind, _ = V2.resolve_base(task["arr"], task["gtq"], c2)
        T = [{"quad": quad_of[rid], "self_pos": -1} for rid in task["vp"]]
        res = V2.image_rows(S.MOD, gray, mask, base_q, T, c2, base_kind=kind)
        for rid, r in zip(task["vp"], res):
            td = SF.thermal_descriptor(rise, mask, quad_of[rid], task["fp"])
            # float32 first: v1 took these numbers from its float32 crop_cls_probs columns (same prompt rounding)
            rows[rid].update({f"vp_{c}": float(np.float32(r[c])) for c in VP_V2})
            rows[rid].update(vp_t_base=float(td["t_base"]), vp_t_hot_cells=float(td["t_hot_cells"]))
    for rid in task["fill"]:
        quads, pos, mode, n_set = swap_in(task["base"], quad_of[rid], float(task["replace_iou"]))
        f = T3.features_for_set(split, stem, view, quads)
        rows[rid].update({c: float(f[c].iloc[pos]) for c in f.columns})
        rows[rid].update(tv_mode=mode, n_modules=float(len(task["base"])))
    out = {"rows": rows, "stem": stem}
    if task["bbox"]:
        out["bbox"] = {"IR": _bbox(mask), "EO": _bbox(V.load_mask(split, "EO", stem))}
    return out


# ============================================================================= feature construction
def _crop_feats(crop: pd.DataFrame) -> pd.DataFrame:
    """IR rows of crop_cls_probs as feature columns (+ s3_<cid> expanded from cause_probs)."""
    ir = crop[crop["mod"] == S.MOD]
    keep = ["key", "view", "source", "cand_id", "gt_idx"]
    cols = [c for c in ir.columns if c in P_COLS or c in V3_STORE or c in ("tv_mode", "n_modules", "pl_heldout")
            or c.startswith(("emb_", "ctx_"))]
    out = ir[keep + cols].copy()
    dup = int(out.duplicated(keep).sum())
    if dup:
        raise ValueError(f"crop_cls_probs: {dup} duplicated IR rows on {keep}")
    ids = S.cids()
    if "cause_probs" in ir.columns and len(ir):
        P = np.stack([S.pvec(s, ids) for s in ir["cause_probs"]])
    else:
        P = np.full((len(ir), len(ids)), np.nan)
    for j, c in enumerate(ids):
        out[f"s3_{c}"] = P[:, j]
    return out


def _attach_crop(inst: pd.DataFrame, cf: pd.DataFrame) -> pd.DataFrame:
    inst = inst.copy()
    inst["_rid"] = np.arange(len(inst))
    g = inst[inst["source"] == "gt"].merge(
        cf[cf["source"] == "gt"].drop(columns=["source", "cand_id"]), on=["key", "view", "gt_idx"], how="left")
    c = inst[inst["source"] != "gt"].merge(
        cf[cf["source"] == "cand"].drop(columns=["source", "gt_idx"]), on=["key", "view", "cand_id"], how="left")
    out = pd.concat([g, c], ignore_index=True).sort_values("_rid", kind="stable").reset_index(drop=True)
    if len(out) != len(inst):
        raise RuntimeError(f"stage-4 rows changed while attaching crop_cls_probs ({len(inst)} -> {len(out)})")
    return out.drop(columns=["_rid"])


def _xm_mod(df: pd.DataFrame, cand: pd.DataFrame, crop: pd.DataFrame, bbox: dict, xm: dict) -> np.ndarray:
    """xm_e restricted to EO candidates whose centre (normalised to the EO foreground bbox) lies within
    xmodal.match_tol (L-inf) of the IR module centre (normalised to the IR foreground bbox). UNVALIDATED
    approximation: v1 has no EO<->IR registration."""
    t_e, tol = float(xm["t_e"]), float(xm["match_tol"])
    eo = crop[(crop["mod"] == "EO") & (crop["source"] == "cand") & (crop["p_anom"] >= t_e)][["key", "cand_id"]]
    eo = eo[eo["key"].isin({C.key_of(sp, "EO", st) for sp, st in zip(df["split"], df["stem"])})]
    cen: dict = {}
    if len(eo):
        ec = cand[cand["mod"] == "EO"][["key", "cand_id", "poly"]].merge(eo, on=["key", "cand_id"], how="inner")
        for key, poly in zip(ec["key"], ec["poly"]):
            cen.setdefault(C.parse_key(key)[2], []).append(_quad(poly).mean(axis=0))
    out = np.zeros(len(df), bool)
    for i, (stem, poly) in enumerate(zip(df["stem"], df["poly"])):
        pts = cen.get(stem)
        bb = bbox.get(stem)
        if not pts or bb is None:
            continue
        bi, be = bb["IR"], bb["EO"]
        c = _quad(poly).mean(axis=0)
        u = np.array([(c[0] - bi[0]) / max(bi[2] - bi[0], 1.0), (c[1] - bi[1]) / max(bi[3] - bi[1], 1.0)])
        E = np.asarray(pts, np.float64)
        w = np.stack([(E[:, 0] - be[0]) / max(be[2] - be[0], 1.0), (E[:, 1] - be[1]) / max(be[3] - be[1], 1.0)], 1)
        out[i] = bool((np.abs(w - u[None]).max(axis=1) <= tol).any())
    return out


def featurize(inst: pd.DataFrame, cand: pd.DataFrame, crop: pd.DataFrame, workers: int | None = None) -> pd.DataFrame:
    """Feature table of the given instance rows (see module docstring). Rows with source 'cand' and cand_id < 0 are
    polygons without candidate (S5_fill): their thermal_v3 columns are computed on the polygon."""
    fp = S.p4("features")
    xm = S.p4("xmodal")
    inst = inst.reset_index(drop=True)
    if inst.empty:
        raise RuntimeError("stage 4: no rows to featurise")
    df = _attach_crop(inst, _crop_feats(crop))
    is_poly = ((df["source"] == "cand") & (df["cand_id"] < 0)).to_numpy()
    quads = [_quad(p) for p in df["poly"]]
    # ---- per-view contexts over the images that carry rows
    keys = set(df["key"]) | {C.key_of(sp, "EO", st) for sp, st in zip(df["split"], df["stem"])}
    with V.timed("s4v2_features.context"):
        ctx = {v: context_from(cand, crop, v, keys) for v in sorted(set(df["view"]), key=V.VIEWS.index)}
    extra = []
    for key, view, q in zip(df["key"], df["view"], quads):
        g = SF.quad_geom(q, C.IMG_WH[S.MOD])
        f = {k: v for k, v in g.items() if not k.startswith("_")}
        f.update(ctx[view].image_feats(key, q, g["_area"]))
        f.update(ctx[view].paired_feats(key, f["i_n_mod"]))
        extra.append(f)
    df = pd.concat([df, pd.DataFrame(extra, index=df.index)], axis=1)
    # ---- cross-modal evidence (image level)
    eo = crop[(crop["mod"] == "EO") & (crop["source"] == "cand")]
    eo_max = eo.groupby("key")["p_anom"].max().to_dict()
    df["pair_eo_crack_p"] = [float(eo_max.get(C.key_of(sp, "EO", st), 0.0)) for sp, st in zip(df["split"], df["stem"])]
    df["xm_e"] = df["pair_eo_crack_p"].to_numpy() >= float(xm["t_e"])
    # ---- per-image jobs
    c2 = SF.v2_cfg()
    rep_iou = float((V.cfg().get("stage3") or {}).get("v2set", {}).get("replace_iou", 0.3))
    gt_all = C.load_gt(S.MOD) if (df["split"] == "train").any() else {}
    tasks, seen = [], set()
    for (split, stem, view), g in df.groupby(["split", "stem", "view"], sort=True):
        key = C.key_of(split, S.MOD, stem)
        d = ctx[view].by_key.get(key)
        rid = [int(i) for i in g.index]
        vp = rid if view == "orig" else []
        fill = [i for i in rid if is_poly[i]]
        tasks.append({"split": split, "stem": stem, "view": view, "items": [(i, quads[i].tolist()) for i in rid],
                      "vp": vp, "arr": d["arr"] if d is not None else None,
                      "gtq": ([C.quad_from_points(o["points"]).tolist() for o in gt_all.get(key, [])] or None)
                      if split == "train" else None,
                      "fill": fill, "base": [q.tolist() for q in ctx[view].module_quads(key)] if fill else [],
                      "fp": fp, "v2c": c2, "replace_iou": rep_iou, "bbox": (split, stem) not in seen})
        seen.add((split, stem))
    tasks.sort(key=lambda t: -(len(t["items"]) * (1 + len((t["arr"] or {}).get("quads", [])))))
    n_w = int(fp["workers"] if workers is None else workers)
    res: dict = {}
    bbox: dict = {}
    with V.timed("s4v2_features.images"):
        if n_w <= 1 or len(tasks) < 4:
            it = map(_image_job, tasks)
            for out in it:
                res.update(out["rows"])
                if "bbox" in out:
                    bbox[out["stem"]] = out["bbox"]
        else:
            with V.pool(min(n_w, len(tasks))) as pool:
                for out in pool.imap_unordered(_image_job, tasks, chunksize=2):
                    res.update(out["rows"])
                    if "bbox" in out:
                        bbox[out["stem"]] = out["bbox"]
    job = pd.DataFrame.from_dict(res, orient="index").reindex(df.index)
    for c in ["g_fg_frac"] + [f"vp_{k}" for k in VP_V2] + ["vp_t_base", "vp_t_hot_cells"]:
        if c not in job.columns:
            job[c] = np.nan
    df["g_fg_frac"] = job["g_fg_frac"].to_numpy(np.float64)
    for c in V3_STORE + ["tv_mode", "n_modules"]:
        if c not in df.columns:
            df[c] = None if c == "tv_mode" else np.nan
    if is_poly.any():                                      # thermal_v3 of the polygons (+ levels per domain)
        for c in V3_STORE + ["n_modules"]:                 # float32 / int columns of crop_cls_probs: no lossy setitem
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float64)
        df["tv_mode"] = df["tv_mode"].astype(object)
        pc = [c for c in job.columns if c in set(T3.FEATURE_COLS_V3) | set(T3.AUX_COLS_V3) | set(T3.LEGACY_COLS)]
        df.loc[is_poly, pc] = job.loc[is_poly, pc].to_numpy(np.float64)
        df.loc[is_poly, "tv_mode"] = job.loc[is_poly, "tv_mode"].to_numpy()
        df.loc[is_poly, "n_modules"] = job.loc[is_poly, "n_modules"].to_numpy(np.float64)
        for (dom, split), g in df[is_poly].groupby(["domain", "split"]):
            lv = T3.ecdf_levels(g[pc].astype(np.float64), dom, split)
            df.loc[g.index, list(lv.columns)] = lv.to_numpy(np.float64)
    df["xm_e_mod"] = _xm_mod(df, cand, crop, bbox, xm)
    # ---- report-only / prompt-only columns
    df["x_ir_pseudo"] = [float(V.is_pseudo(k)) for k in df["key"]]
    df["grp_low_res"] = df["low_res_flag"].astype(np.float64) if "low_res_flag" in df.columns else np.nan
    orig = (df["view"] == "orig").to_numpy()
    vp = {"n_mod_text": np.floor(df["i_n_mod"].fillna(0.0)), "i_n_mod": df["i_n_mod"], "g_rel_area": df["g_rel_area"],
          "g_aspect": df["g_aspect"], "g_cx": df["g_cx"], "g_cy": df["g_cy"], "g_log_area": df["g_log_area"],
          "x_ir_pseudo": df["x_ir_pseudo"], "pair_max_p": df["pair_max_p"], "pair_n_mod": df["pair_n_mod"],
          "pair_eo_absz_max": df["pair_eo_absz_max"], "pair_eo_highlight_max": df["pair_eo_highlight_max"]}
    for k in VP_V2 + ["t_base", "t_hot_cells"]:
        vp[k] = job[f"vp_{k}"]
    vpf = pd.DataFrame({f"vp_{k}": np.where(orig, np.asarray(vp[k], dtype=np.float64), np.nan) for k in VP_COLS},
                       index=df.index)
    df = pd.concat([df.drop(columns=[c for c in vpf.columns if c in df.columns]), vpf], axis=1)
    num = [c for c in df.columns if c not in HEAD_COLS and c not in ("tv_mode", "xm_e", "xm_e_mod", "pl_heldout")]
    for c in num:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["tv_mode"] = df["tv_mode"].astype(object).where(df["tv_mode"].notna(), None)
    if "pl_heldout" in df.columns:                           # rows without a Stage-3 row (a pool candidate Stage 3
        ph = df["pl_heldout"].astype(object)                 # did not score, a filled polygon) leave NaN in the bool
        df["pl_heldout"] = ph.where(ph.notna(), False).astype(bool)   # column: keep it a plain bool, never object
    df["xm_e"] = df["xm_e"].astype(bool)
    df["xm_e_mod"] = df["xm_e_mod"].astype(bool)
    head = [c for c in HEAD_COLS if c in df.columns]
    return df[head + [c for c in df.columns if c not in head]]


def feature_columns(df: pd.DataFrame, drop=()) -> list:
    """Numeric classifier inputs: FEAT_PRE prefix selection + thermal_v3 FEATURE_COLS_V3, never AUX / LEGACY /
    `vp_*` / v3_score / pair_eo_crack_p (= pair_max_p), minus `drop` (names or prefixes); all-NaN columns are left
    out."""
    drop = tuple(drop or ())
    v3 = set(T3.FEATURE_COLS_V3)
    cols = [c for c in df.columns
            if (c.startswith(FEAT_PRE) or c in v3) and c not in FEAT_NEVER and not c.startswith("vp_")
            and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
            and not (drop and c.startswith(drop))]
    return [c for c in cols if df[c].notna().any()]


def build(kind: str, workers: int | None = None) -> pd.DataFrame:
    cand, crop = load_upstream(kind)
    inst = instances(kind, cand, crop)
    if inst.empty:
        raise RuntimeError(f"stage 4: the pool of {kind} is empty ({V.tbl(kind, 'candidates')} has "
                           f"{int((cand['mod'] == S.MOD).sum())} IR candidates) - check stage4.pool")
    df = featurize(inst, cand, crop, workers)
    return df.sort_values(["split", "stem", "view", "source", "cand_id", "gt_idx"], kind="stable").reset_index(drop=True)


def build_fill_rows(req: pd.DataFrame, kind: str = "test", workers: int | None = None) -> pd.DataFrame:
    """Feature rows for S5_fill request rows that have no Stage-4 row: `req` has key, view, cand_id (-1 = polygon
    without candidate), poly and, for polygons, fill_id. Candidates take their own consensus quad and Stage-3
    columns; polygons are treated as a module of the image's ImageContext (thermal_v3 computed on them)."""
    if req.empty:
        return pd.DataFrame(columns=HEAD_COLS)
    cand, crop = load_upstream(kind)
    ir = cand[cand["mod"] == S.MOD].set_index(["key", "view", "cand_id"])["poly"]
    rows = []
    for r in req.itertuples(index=False):
        split, mod, stem = C.parse_key(r.key)
        if mod != S.MOD:
            raise ValueError(f"fill request row for a non-IR key: {r.key}")
        cid = int(r.cand_id)
        if cid >= 0:
            if (r.key, r.view, cid) not in ir.index:
                raise KeyError(f"fill request: candidate ({r.key}, {r.view}, {cid}) is not in {V.tbl(kind, 'candidates')}")
            poly, fid = ir.loc[(r.key, r.view, cid)], -1
        else:
            poly, fid = C.poly_to_json(_quad(r.poly)), int(r.fill_id)
            if fid < 0:
                raise ValueError(f"fill request: polygon row of {r.key} without fill_id")
        rows.append({"key": r.key, "split": split, "mod": S.MOD, "stem": stem, "source": "cand", "cand_id": cid,
                     "gt_idx": -1, "view": r.view, "label": S.LABEL, "poly": poly, "pool_reason": "fill",
                     "vlm_priority": 0.0, "cause": None, "gt_iou": np.nan, "filled": True, "fill_id": fid})
    return featurize(_finish_instances(pd.DataFrame(rows)), cand, crop, workers)


# ============================================================================= resumability
FEAT_VERSION = 1                                          # bump when the meaning of a stored column changes


def sig_path(kind: str):
    return S.S4_SCRATCH / f"features_{kind}.sig.json"


def _stat(p) -> list | None:
    return [p.stat().st_size, p.stat().st_mtime_ns] if p.exists() else None


def input_signature(kind: str) -> dict:
    """Identity of everything a feature table is computed from."""
    c = V.cfg()
    conf = {"pool": S.p4("pool"), "features": {k: v for k, v in S.p4("features").items() if k != "workers"},
            "xmodal": {k: S.p4("xmodal")[k] for k in ("t_e", "match_tol")},
            "cand_min_iou": S.p4("clf")["cand_min_iou"], "v2set": (c.get("stage3") or {}).get("v2set"),
            "seed": S.seed()}
    return {"version": FEAT_VERSION, "kind": kind, "smoke": bool(V.SMOKE),
            "candidates": _stat(V.tbl(kind, "candidates")), "crop_cls_probs": _stat(V.tbl(kind, "crop_cls_probs")),
            "folds": _stat(V.folds_path()) if kind == "oof" else None,
            "cfg": hashlib.md5(json.dumps(conf, sort_keys=True, default=str).encode()).hexdigest()}


def is_current(kind: str) -> bool:
    return (S.FEAT[kind].exists() and sig_path(kind).exists()
            and V.read_json(sig_path(kind)) == S.jclean(input_signature(kind)))


# ============================================================================= report / main
def summarize(df: pd.DataFrame) -> dict:
    out = {"n_rows": int(len(df)), "n_features": len(feature_columns(df)), "by": {}}
    for (view, src), g in df.groupby(["view", "source"]):
        d = {"n": int(len(g)), "n_images": int(g["key"].nunique()),
             "by_domain": {k: int(v) for k, v in g["domain"].value_counts().items()},
             "pool_reason": {k: int(v) for k, v in g["pool_reason"].value_counts().items()},
             "n_with_cause": int(g["cause"].notna().sum()),
             "cause_counts": {k: int(v) for k, v in g["cause"].value_counts().items()},
             "xm_e": int(g["xm_e"].sum()), "xm_e_mod": int(g["xm_e_mod"].sum()),
             "missing_stage3": int(g["p_anom"].isna().sum()) if "p_anom" in g else int(len(g)),
             "missing_v3": int(g[T3.FEATURE_COLS_V3[0]].isna().sum())}
        if view == "orig":
            d["vp_missing"] = int(g["vp_v2_dself"].isna().sum())
            d["vp_low_res_share"] = float((g["vp_low_res_flag"] >= 0.5).mean()) if len(g) else None
            d["vp_n_mod_ge_28_share"] = float((g["vp_n_mod_text"] >= 28).mean()) if len(g) else None
        out["by"][f"{view}/{src}"] = d
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kinds", default="oof,test")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=None, help="override stage4.features.workers")
    args = ap.parse_args(argv)
    kinds = [k for k in args.kinds.split(",") if k]
    bad = [k for k in kinds if k not in ("oof", "test")]
    if bad:
        raise SystemExit(f"--kinds: unknown {bad} (oof, test)")
    C.seed_everything(S.seed())
    rb.load_bank()                                           # fail early when the v1 sentence bank is missing
    rep = S.report_section("features")
    for kind in kinds:
        if not args.force and is_current(kind):
            print(f"[s4v2_features] {S.FEAT[kind]} is current (inputs unchanged; --force rebuilds)", flush=True)
            continue
        if S.FEAT[kind].exists() and not args.force:
            print(f"[s4v2_features] {kind}: inputs changed since {S.FEAT[kind].name} was written -> rebuild", flush=True)
        sig = S.jclean(input_signature(kind))                # taken BEFORE the build: a concurrent upstream rewrite
        with V.timed(f"s4v2_features.{kind}"):               # then shows up as a mismatch on the next run
            df = build(kind, args.workers)
            V.save_df(df, S.FEAT[kind])
            V.write_json(sig_path(kind), sig)
        rep[kind] = summarize(df)
        vo = df[df["view"] == "orig"]
        print(f"[s4v2_features] {kind}: {len(df)} rows ({int((df['source'] == 'gt').sum())} gt, "
              f"{int((df['source'] == 'cand').sum())} cand; domains {df['domain'].value_counts().to_dict()}), "
              f"{rep[kind]['n_features']} classifier features, xm_e on {int(df['xm_e'].sum())} rows, "
              f"low-res prompt branch {float((vo['vp_low_res_flag'] >= 0.5).mean()) if len(vo) else 0:.1%} "
              f"-> {S.FEAT[kind]}", flush=True)
    S.report_update("features", S.jclean(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
