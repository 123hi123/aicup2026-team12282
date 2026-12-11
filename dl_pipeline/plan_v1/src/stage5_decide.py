# -*- coding: utf-8 -*-
"""Stage 5 decision function (PLAN.md strategy 4 geometry post-processing + strategy 5 reason choice).

    objs = decide(image_candidates_df, mask, params, mod)          # -> [{label, points, reason?}, ...]
    objs, meta = decide(..., return_meta=True)                      # + per-object provenance / scores

Pure function of (Stage-2 fused candidates of ONE image merged with the Stage-3/4 columns, the image's
non-black mask, a params dict, the modality).  No IO, no global state except memoised sentence selection.

Input columns (SCHEMAS.md; missing columns get neutral defaults):
  poly, cand_id, f_panel_seg, f_panel_obb, f_vote, f_max_panel, f_anom_seg, f_anom_obb, f_max_anom,
  mask_frac, corner_std, rel_area, area, aspect                                       (stage 2 candidates)
  p_anom, p_anom_convnext, p_anom_swin, cls_cause_probs (JSON)
                                       (stage 3 crop_cls_probs, renamed by stage5_engine.merge_tables)
  v2_u_dself, v2_u_zknn                (末端亮點 v2 evidence of IR candidates as reference-ECDF levels in [0, 1] of the
                                        stage-3 thermal_v2 columns v2_dself / v2_zknn, per IR domain - gray or
                                        pseudo-colour - see stage5_engine.add_v2_levels; NaN = unavailable)
  rsn_reason, rsn_cause_probs (JSON)   (stage 4 reason_mbr, renamed by stage5_engine.merge_tables)
`mask` is a bool HxW array, a precomputed `MaskInfo` (faster when reused), or None (mask steps skipped).

Steps (every one switchable through params; per-modality values live in params[mod]):
  a) scores      panel_score = weighted combo of f_panel_seg/f_panel_obb/f_vote/f_max_panel ('weighted'),
                 or raw f_max_panel ('max'), or a logistic model fit on OOF ('learned', coefficients in
                 params['lr'][mod]; an OOF image (Cands.fold >= 0) is scored with the model fitted on the OTHER
                 folds, params['lr'][mod]['by_fold'][str(fold)], so the search never evaluates the learned scorer
                 in-sample; test images use the all-fold model).  anom_score (PLAN 策略 3, last bullet) = weighted fusion of the two detector
                 anomaly probabilities and the two v2-fused Stage-3 classifiers (no hard z override):
                     anom_w * [w_cls_convnext * p_convnext + (1-w_cls_convnext) * p_swin]
                   + (1-anom_w) * [w_anom_seg * f_anom_seg + (1-w_anom_seg) * f_anom_obb]
                 (= four non-negative weights summing to 1, see anom_weights(); 'max' uses f_max_anom as the
                 detector part; 'learned' uses the logistic anomaly model unless anom_mode='fused').
                 module_score = max of the two.
  b) keep        module_score >= t_keep and mask_frac >= t_mask (black-background hallucination removal).
  c) dedup       greedy polygon NMS in module_score order: drop j if IoU(i,j) > t_nms or |i∩j|/|j| > t_contain;
                 then drop j if the already-kept higher-ranked quads cover > t_union of j (merged boxes).
  d) snap        quad that alone covers (>= snap_cov) one isolated mask component that no other kept quad
                 touches (<= snap_other) -> quad_from_mask(component ∩ offset(quad, snap_dil)) if IoU >= snap_min_iou.
  e) recover     mask components covered < rec_cov by the kept quads: residual (minus rec_margin, opened by
                 rec_open) components with area >= max(rec_min_px, rec_min_area_rel * median kept area) and
                 quad fill >= rec_fill -> new solar_panel quads (optionally split evenly along a strip, rec_split).
                 A recovered quad is rejected if more than rec_max_overlap of its area lies on emitted / already
                 recovered quads or if it contains more than rec_max_contain of any of them (hull of a ring- or
                 L-shaped residual around a kept quad -> nested same-label duplicate: the official r(g) takes the
                 prediction with the LARGEST intersection, so such a quad would beat the well-fitting detection);
                 recovered panels are then also subject to the anomaly mutex (IoU > t_excl or > 60 % contained).
  f) dilate      outward offset (common.offset_poly) of off_px (detector quads) / off_mask_px (mask-derived
                 quads, whose contour runs through boundary-pixel centres) + off_rel * sqrt(area).
  g) labels      anomaly (crack on EO / hotspot on IR) iff anom_score >= t_anom; panels overlapping an anomaly
                 (IoU > t_excl or > 60 % contained) are removed (mutex); other kept quads become solar_panel if
                 the degrade score (module_score | panel_score) >= t_panel.  mutex=False also emits a panel copy.
  g') v2 rescue  (IR only, PLAN 策略 5.4 cliff-safe recall) a kept, de-duplicated IR candidate below t_anom is promoted
                 to hotspot iff its 末端亮點 v2 evidence is very high: v2_u_zknn >= v2_u_zknn_min and
                 v2_u_dself >= v2_u_dself_min and its rank by r = mean(v2_u_dself, v2_u_zknn) among the image's kept
                 quads <= v2_rank_max (0 = no rank limit) and anom_score >= v2_min_anom.  Thresholds are ECDF levels
                 of the candidate's own IR domain (never absolute gray-unit thresholds on pseudo-colour test IR).
  h) reasons     reason_mode 'stage4' (Stage-4 MBR sentence) | 'mbr4' (re-run MBR on Stage-4 fused cause probs) |
                 'stage3_mbr' (MBR on Stage-3 cause probs) | 'medoid_argmax' | 'const_prior' | 'const_harmonic';
                 fallback chain stage4 -> stage3 MBR -> label-prior MBR; never empty. MBR selections made here use
                 the same scoring as Stage 4 (params['global']: mbr_blend = lam of lam*S + (1-lam)*S_loo, None = S;
                 mbr_cause_weights = Stage 4's harmonic-mean protection weights, None = unweighted).
Output: python floats, 4 points, valid simple polygons, clipped to the image (clip_to_image), <= max_objects.
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from functools import lru_cache

import cv2
import numpy as np
import shapely

import common

# ----------------------------------------------------------------------------- parameters
DEFAULT_MOD = {
    # a) scores
    "score_mode": "weighted",       # weighted | max | learned
    "w_panel_seg": 1.0, "w_panel_obb": 1.0, "w_vote": 0.5, "w_max_panel": 0.5,
    "w_anom_seg": 0.5,              # detector anomaly combo = w * f_anom_seg + (1-w) * f_anom_obb
    "use_cls": True,                # use Stage-3 p_anom (False = detector-only anomaly score)
    "anom_w": 0.6,                  # weight of the Stage-3 classifiers in anom_score
    "w_cls_convnext": 0.5,          # classifier combo = w * p_anom_convnext + (1-w) * p_anom_swin
    "anom_mode": "auto",            # auto: anomaly score follows score_mode | fused: always the weighted 4-way fusion
    # g') 末端亮點 v2 rescue (IR only; ECDF levels in the candidate's IR domain)
    "v2_rescue": False, "v2_u_zknn_min": 0.995, "v2_u_dself_min": 0.99, "v2_rank_max": 1, "v2_min_anom": 0.0,
    # b) keep
    "keep": True, "t_keep": 0.15,
    "mask_filter": True, "t_mask": 0.5,
    # c) duplicate suppression
    "nms": True, "t_nms": 0.5, "t_contain": 0.8,
    "union_cover": True, "t_union": 0.85,
    # d) mask snapping
    "snap": True, "snap_cov": 0.9, "snap_other": 0.03, "snap_dil": 3.0, "snap_min_iou": 0.75,
    # e) uncovered-foreground recovery
    "recover": True, "rec_cov": 0.97, "rec_min_area_rel": 0.5, "rec_min_px": 30.0, "rec_margin": 1,
    "rec_open": 3, "rec_fill": 0.6, "rec_empty": True, "rec_max_add": 40,
    "rec_max_overlap": 0.1, "rec_max_contain": 0.5,
    "rec_split": False, "rec_split_tol": 0.3, "rec_split_max": 12,
    # f) dilation
    "dilate": True, "off_px": 0.5, "off_rel": 0.0, "off_mask_px": 0.5,
    # g) labels / mutual exclusion
    "t_anom": 0.5, "mutex": True, "t_excl": 0.3, "degrade": "module", "t_panel": 0.0,
}
MOD_OVERRIDES = {"EO": {"snap_dil": 3.0, "rec_open": 3}, "IR": {"snap_dil": 2.0, "rec_open": 2, "rec_min_px": 20.0}}
DEFAULT_GLOBAL = {
    "reason_mode": "stage4",        # stage4 | mbr4 | stage3_mbr | medoid_argmax | const_prior | const_harmonic
    "mbr_pool": "all",              # all | train  (candidate pool for MBR selections done here)
    "mbr_blend": None,              # lam (Stage 4 mbr_params.json) of the MBR scoring matrix; None -> S
    "mbr_cause_weights": None,      # {cluster: w} (Stage 4 mbr_params.json cause_weights); None -> unweighted
    "clip_to_image": True,
    "max_objects": 500,
    "round": 2,                     # decimals of emitted coordinates
}
REASON_MODES = ("stage4", "mbr4", "stage3_mbr", "medoid_argmax", "const_prior", "const_harmonic")

FEATS = ("f_panel_seg", "f_panel_obb", "f_vote", "f_max_panel", "f_anom_seg", "f_anom_obb", "f_max_anom",
         "mask_frac", "corner_std", "rel_area", "area", "aspect", "n_src", "n_src_total")
FEAT_DEFAULT = {"mask_frac": 1.0, "rel_area": 1.0, "corner_std": 0.0, "aspect": 1.0}
# optional Stage-2 consensus features (stage2_candidates.EXTRA_COLS) - loaded when present, NaN -> 0
OPT_FEATS = ("f_conf_max", "f_panel_mean", "f_anom_mean", "f_anom_ratio", "f_src_seg", "f_src_obb", "f_mean_iou",
             "f_arch_iou", "f_overlap_max", "f_cover_hi", "f_conf_rank")
# features of the optional 'learned' scorers (logistic regression fit by stage5_search on OOF candidates)
LR_FEATS = {
    "module": ("f_panel_seg", "f_panel_obb", "f_vote", "f_max_panel", "f_anom_seg", "f_anom_obb", "f_max_anom",
               "mask_frac", "corner_std", "log_rel_area"),
    # p_anom_f is replaced by p_cnx_f + p_swin_f (the two classifiers separately) when both columns exist
    "anom": ("f_anom_seg", "f_anom_obb", "f_max_anom", "f_panel_seg", "f_panel_obb", "f_vote", "mask_frac",
             "p_anom_f", "has_cls"),
    "anom_det": ("f_anom_seg", "f_anom_obb", "f_max_anom", "f_panel_seg", "f_panel_obb", "f_vote", "mask_frac"),
}
# appended to LR_FEATS[name] by stage5_engine.fit_lr_models when the column exists in the OOF table
LR_EXTRA = {
    "module": ("f_panel_mean", "f_mean_iou", "f_arch_iou", "f_overlap_max", "f_cover_hi", "f_conf_rank"),
    "anom": ("f_anom_mean", "f_anom_ratio"),
    "anom_det": ("f_anom_mean", "f_anom_ratio"),
}
# The 末端亮點 v2 columns are deliberately NOT logistic-score inputs: they are in gray units / gray-domain ECDF levels
# and train IR is all gray while 200/696 test IR are pseudo-colour (thermal_v2 validation: absolute thresholds do not
# transfer).  They enter the anomaly score through the v2-fused Stage-3 classifiers and the domain-aware rescue only.


def default_params() -> dict:
    """Full default parameter set (both modalities)."""
    return {"version": 1, "global": dict(DEFAULT_GLOBAL),
            **{m: {**DEFAULT_MOD, **MOD_OVERRIDES[m]} for m in common.MODS}, "lr": {}}


def resolve_params(params: dict | None, mod: str) -> dict:
    """Flat effective parameters for one modality (defaults <- params['global'] <- params[mod]) + lr models."""
    params = params or {}
    p = {**DEFAULT_GLOBAL, **DEFAULT_MOD, **MOD_OVERRIDES.get(mod, {})}
    p.update(params.get("global", {}))
    p.update(params.get(mod, {}))
    p["lr"] = (params.get("lr") or {}).get(mod)
    return p


def params_signature(params: dict, mod: str) -> str:
    """Canonical string of everything that influences decide() for `mod` (cache key)."""
    return json.dumps(resolve_params(params, mod), sort_keys=True, default=float)


# ----------------------------------------------------------------------------- candidates
@dataclass
class Cands:
    """Parsed candidates of one image (built once, reused across many decide() calls)."""
    mod: str
    cand_id: np.ndarray
    quads: np.ndarray                    # (n, 4, 2) float64, ordered
    feat: dict
    p_anom: np.ndarray                   # NaN = no Stage-3 prediction
    cause3: list = field(default_factory=list)    # dict | None per candidate (Stage-3 cause probs)
    cause4: list = field(default_factory=list)    # dict | None (Stage-4 fused cause probs)
    reason4: list = field(default_factory=list)   # str | None (Stage-4 MBR sentence)
    p_cnx: np.ndarray | None = None      # Stage-3 per-architecture probabilities (NaN = missing -> p_anom)
    p_swin: np.ndarray | None = None
    v2_ud: np.ndarray | None = None      # 末端亮點 v2 ECDF levels (IR; NaN = unavailable)
    v2_uz: np.ndarray | None = None
    fold: int = -1                       # OOF image: its fold (selects the cross-fitted 'learned' scorer); test: -1

    def __post_init__(self):
        n = len(self.cand_id)
        for f in ("p_cnx", "p_swin", "v2_ud", "v2_uz"):
            if getattr(self, f) is None:
                setattr(self, f, np.full(n, np.nan))

    def __len__(self):
        return len(self.cand_id)


def _json_dict(v):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return None
    if isinstance(v, dict):
        return v
    try:
        d = json.loads(v)
    except (TypeError, ValueError):
        return None
    return d if isinstance(d, dict) and d else None


def _as_quad(poly) -> np.ndarray:
    q = common.poly_from_json(poly) if isinstance(poly, str) else np.asarray(poly, dtype=np.float64)
    q = q.reshape(-1, 2)
    return common.order_quad(q) if len(q) == 4 else common.quad_from_points(q)


def prepare_candidates(df, mod: str) -> Cands:
    """DataFrame (rows of one image) -> Cands. Accepts None / empty."""
    n = 0 if df is None else len(df)
    if n == 0:
        z = np.zeros(0)
        return Cands(mod, np.zeros(0, dtype=np.int64), np.zeros((0, 4, 2)), {f: z for f in FEATS}, z, [], [], [])
    cols = set(df.columns)
    quads = np.stack([_as_quad(s) for s in df["poly"].tolist()])
    feat = {}
    for f in FEATS:
        d = FEAT_DEFAULT.get(f, 0.0)
        v = df[f].to_numpy(dtype=np.float64, na_value=np.nan) if f in cols else np.full(n, d)
        feat[f] = np.where(np.isfinite(v), v, d)
    for f in OPT_FEATS:
        if f in cols:
            v = df[f].to_numpy(dtype=np.float64, na_value=np.nan)
            feat[f] = np.where(np.isfinite(v), v, 0.0)
    if "area" not in cols:
        feat["area"] = np.array([common.poly_area(q) for q in quads])

    def col(name):
        return df[name].to_numpy(dtype=np.float64, na_value=np.nan) if name in cols else np.full(n, np.nan)
    p_anom = col("p_anom")
    c3 = [_json_dict(v) for v in df["cls_cause_probs"].tolist()] if "cls_cause_probs" in cols else [None] * n
    c4 = [_json_dict(v) for v in df["rsn_cause_probs"].tolist()] if "rsn_cause_probs" in cols else [None] * n
    r4 = ([r if isinstance(r, str) and r.strip() else None for r in df["rsn_reason"].tolist()]
          if "rsn_reason" in cols else [None] * n)
    cid = df["cand_id"].to_numpy(dtype=np.int64) if "cand_id" in cols else np.arange(n, dtype=np.int64)
    return Cands(mod, cid, quads, feat, p_anom, c3, c4, r4, p_cnx=col("p_anom_convnext"), p_swin=col("p_anom_swin"),
                 v2_ud=col("v2_u_dself"), v2_uz=col("v2_u_zknn"))


# ----------------------------------------------------------------------------- mask info
class MaskInfo:
    """Connected components of a non-black mask with packed per-component crops (memory ~ fg/8 bytes)."""
    __slots__ = ("shape", "n", "bbox", "area", "_packed")

    def __init__(self, mask: np.ndarray):
        m = np.ascontiguousarray(mask, dtype=np.uint8)
        self.shape = m.shape
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        self.n = n - 1
        self.bbox = st[1:, :4].astype(np.int64)            # x, y, w, h
        self.area = st[1:, 4].astype(np.float64)
        self._packed = []
        for i in range(1, n):
            x, y, w, h = st[i, :4]
            self._packed.append(np.packbits(lab[y:y + h, x:x + w] == i, axis=None))

    def crop(self, c: int) -> np.ndarray:
        x, y, w, h = self.bbox[c]
        return np.unpackbits(self._packed[c], count=int(w * h)).reshape(int(h), int(w)).astype(bool)


def as_mask_info(mask):
    if mask is None or isinstance(mask, MaskInfo):
        return mask
    return MaskInfo(mask)


# ----------------------------------------------------------------------------- small geometry helpers
def _polys(quads: np.ndarray):
    return shapely.polygons(quads) if len(quads) else np.zeros(0, dtype=object)


def _quad_area(quads: np.ndarray) -> np.ndarray:
    if len(quads) == 0:
        return np.zeros(0)
    x, y = quads[..., 0], quads[..., 1]
    return 0.5 * np.abs(np.sum(x * np.roll(y, -1, axis=1) - y * np.roll(x, -1, axis=1), axis=1))


def _fill(canvas: np.ndarray, quad: np.ndarray, value: int, ox: int = 0, oy: int = 0):
    """Rasterise a quad (sub-pixel via fixed-point shift) into canvas whose origin is (ox, oy)."""
    pts = np.round((np.asarray(quad, dtype=np.float64) - (ox, oy)) * 16.0).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(canvas, [pts], int(value), lineType=cv2.LINE_8, shift=4)


def _quad_bboxes(quads: np.ndarray) -> np.ndarray:
    if len(quads) == 0:
        return np.zeros((0, 4))
    return np.concatenate([quads.min(axis=1), quads.max(axis=1)], axis=1)      # x0, y0, x1, y1


def _offset(q: np.ndarray, px: float) -> np.ndarray:
    if abs(px) < 1e-6:
        return q
    o = common.offset_poly(q, px)
    return o if o is not None and len(o) == 4 else q


def _sides(q: np.ndarray):
    e = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    a, b = 0.5 * (e[0] + e[2]), 0.5 * (e[1] + e[3])
    return max(a, b), max(min(a, b), 1e-6)


# ----------------------------------------------------------------------------- a) scores
def lr_features(C: Cands, names) -> np.ndarray:
    f = C.feat
    det_anom = 0.5 * (f["f_anom_seg"] + f["f_anom_obb"])
    cols = []
    for nm in names:
        if nm == "log_rel_area":
            cols.append(np.log(np.clip(f["rel_area"], 1e-3, None)))
        elif nm == "p_anom_f":
            cols.append(np.where(np.isfinite(C.p_anom), C.p_anom, det_anom))
        elif nm in ("p_cnx_f", "p_swin_f"):
            pa = np.where(np.isfinite(C.p_anom), C.p_anom, det_anom)
            v = C.p_cnx if nm == "p_cnx_f" else C.p_swin
            cols.append(np.where(np.isfinite(v), v, pa))
        elif nm == "has_cls":
            cols.append(np.isfinite(C.p_anom).astype(np.float64))
        else:
            cols.append(f[nm] if nm in f else np.zeros(len(C)))     # optional feature absent -> 0 (as NaN)
    return np.stack(cols, axis=1) if cols else np.zeros((len(C), 0))


def _lr_predict(C: Cands, model: dict) -> np.ndarray:
    X = lr_features(C, model["feats"])
    z = X @ np.asarray(model["coef"], dtype=np.float64) + float(model["intercept"])
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


def classifier_prob(C: Cands, p: dict, det_anom: np.ndarray) -> np.ndarray:
    """Stage-3 part of the anomaly fusion: w_cls_convnext * p_convnext + (1-w) * p_swin; a missing architecture
    falls back to p_anom (their mean), a missing Stage-3 row to the detector combo."""
    pa = np.where(np.isfinite(C.p_anom), C.p_anom, det_anom)
    b = float(np.clip(p.get("w_cls_convnext", 0.5), 0, 1))
    pc = np.where(np.isfinite(C.p_cnx), C.p_cnx, pa)
    ps = np.where(np.isfinite(C.p_swin), C.p_swin, pa)
    return b * pc + (1 - b) * ps


def anom_weights(p: dict) -> dict | str:
    """Effective weights of the anomaly fusion for resolved params (reporting): {seg, obb, convnext, swin} summing
    to 1, or 'learned' / 'max:...' descriptions."""
    lr = p.get("lr") or {}
    if p["score_mode"] == "learned" and lr.get("module") and lr.get("anom") and p.get("anom_mode") != "fused":
        return "learned (logistic, stage5_engine.fit_lr_models)"
    aw = float(np.clip(p["anom_w"], 0, 1)) if p["use_cls"] else 0.0
    b = float(np.clip(p.get("w_cls_convnext", 0.5), 0, 1))
    cls = {"convnext": round(aw * b, 4), "swin": round(aw * (1 - b), 4)}
    if p["score_mode"] == "max" and p.get("anom_mode") != "fused":
        return {"f_max_anom": round(1 - aw, 4), **cls}
    a = float(np.clip(p["w_anom_seg"], 0, 1))
    return {"seg": round((1 - aw) * a, 4), "obb": round((1 - aw) * (1 - a), 4), **cls}


def compute_scores(C: Cands, p: dict):
    """-> (panel_score, anom_score) arrays."""
    f = C.feat
    n = len(C)
    if n == 0:
        return np.zeros(0), np.zeros(0)
    mode = p["score_mode"]
    lr = p.get("lr") or {}
    if C.fold >= 0 and (lr.get("by_fold") or {}).get(str(C.fold)):
        lr = lr["by_fold"][str(C.fold)]                   # OOF image: scorer fitted without its fold
    learned = mode == "learned" and bool(lr.get("module")) and bool(lr.get("anom"))
    if learned:
        s_panel = _lr_predict(C, lr["module"])
        if p.get("anom_mode", "auto") != "fused":
            key = "anom" if p["use_cls"] else ("anom_det" if lr.get("anom_det") else "anom")
            return s_panel, _lr_predict(C, lr[key])
    elif mode == "max":
        s_panel = f["f_max_panel"].copy()
    else:
        w = np.array([p["w_panel_seg"], p["w_panel_obb"], p["w_vote"], p["w_max_panel"]], dtype=np.float64)
        w = np.clip(w, 0, None)
        if w.sum() <= 0:
            w = np.ones(4)
        s_panel = (w[0] * f["f_panel_seg"] + w[1] * f["f_panel_obb"] + w[2] * f["f_vote"]
                   + w[3] * f["f_max_panel"]) / w.sum()
    if mode == "max" and p.get("anom_mode", "auto") != "fused":
        det_anom = f["f_max_anom"].copy()
    else:
        a = float(np.clip(p["w_anom_seg"], 0, 1))
        det_anom = a * f["f_anom_seg"] + (1 - a) * f["f_anom_obb"]
    if p["use_cls"]:
        aw = float(np.clip(p["anom_w"], 0, 1))
        s_anom = aw * classifier_prob(C, p, det_anom) + (1 - aw) * det_anom
    else:
        s_anom = det_anom
    return s_panel, s_anom


# ----------------------------------------------------------------------------- g') v2 rescue
def v2_rank(r: np.ndarray) -> np.ndarray:
    """1-based descending rank (ties share the best rank; NaN -> rank after all finite values)."""
    r = np.where(np.isfinite(r), r, -np.inf)
    srt = np.sort(r)
    return len(r) - np.searchsorted(srt, r, side="right") + 1


def v2_rescue_mask(C: Cands, idx: np.ndarray, s_anom: np.ndarray, is_anom: np.ndarray, p: dict):
    """-> (rescue bool over idx, r = mean ECDF level over idx, rank over idx).  Only kept, de-duplicated quads (idx,
    after keep / NMS) are eligible and ranked, so a duplicate of a hot module cannot push it down the ranking."""
    ud, uz = C.v2_ud[idx], C.v2_uz[idx]
    ok = np.isfinite(ud) & np.isfinite(uz)
    r = np.where(ok, 0.5 * (ud + uz), np.nan)
    rank = v2_rank(r)
    m = (ok & ~is_anom & (uz >= p["v2_u_zknn_min"]) & (ud >= p["v2_u_dself_min"])
         & (s_anom[idx] >= p["v2_min_anom"]))
    if int(p["v2_rank_max"]) > 0:
        m &= rank <= int(p["v2_rank_max"])
    return m, r, rank


# ----------------------------------------------------------------------------- c) duplicate suppression
def _nms(quads: np.ndarray, areas: np.ndarray, p: dict) -> np.ndarray:
    """quads sorted by descending score. Returns kept positions (ascending = score order)."""
    n = len(quads)
    if n <= 1:
        return np.arange(n)
    P = _polys(quads)
    ii, jj = shapely.STRtree(P).query(P, predicate="intersects")
    m = ii < jj
    ii, jj = ii[m], jj[m]
    if len(ii) == 0:
        return np.arange(n)
    inter = shapely.area(shapely.intersection(P[ii], P[jj]))
    ai, aj = areas[ii], areas[jj]
    iou = inter / np.maximum(ai + aj - inter, 1e-9)
    cont_j = inter / np.maximum(aj, 1e-9)
    alive = np.ones(n, dtype=bool)
    if p["nms"]:
        sup = (iou > p["t_nms"]) | (cont_j > p["t_contain"])
        order = np.argsort(ii, kind="stable")
        si, sj, ss = ii[order], jj[order], sup[order]
        bounds = np.searchsorted(si, np.arange(n + 1))
        for i in range(n):
            if not alive[i]:
                continue
            lo, hi = bounds[i], bounds[i + 1]
            if hi > lo:
                js = sj[lo:hi][ss[lo:hi]]
                alive[js] = False
    if p["union_cover"] and p["t_union"] < 1.0:
        order = np.argsort(jj, kind="stable")
        si, sj, sv = ii[order], jj[order], inter[order]
        bounds = np.searchsorted(sj, np.arange(n + 1))
        for j in range(n):
            if not alive[j]:
                continue
            lo, hi = bounds[j], bounds[j + 1]
            if hi > lo:
                cov = sv[lo:hi][alive[si[lo:hi]]].sum() / max(areas[j], 1e-9)
                if cov > p["t_union"]:
                    alive[j] = False
    return np.flatnonzero(alive)


# ----------------------------------------------------------------------------- d/e) mask coverage
def _coverage(quads: np.ndarray, M: MaskInfo, draw_order=None):
    """O[c, j] = pixels of component c inside quad j (overlaps go to the quad drawn last), U[c] = pixels of
    c covered by the union of quads."""
    nq = len(quads)
    O = np.zeros((M.n, nq), dtype=np.int64)
    U = np.zeros(M.n, dtype=np.float64)
    if nq == 0 or M.n == 0:
        return O, U
    bb = _quad_bboxes(quads)
    order = np.arange(nq) if draw_order is None else np.asarray(draw_order)
    for c in range(M.n):
        x, y, w, h = (int(v) for v in M.bbox[c])
        hit = (bb[:, 0] < x + w) & (bb[:, 2] >= x) & (bb[:, 1] < y + h) & (bb[:, 3] >= y)
        if not hit.any():
            continue
        canvas = np.zeros((h, w), dtype=np.int32)
        for j in order:
            if hit[j]:
                _fill(canvas, quads[j], j + 1, x, y)
        vals = canvas[M.crop(c)]
        cnt = np.bincount(vals, minlength=nq + 1)
        O[c] = cnt[1:]
        U[c] = float(len(vals) - cnt[0])
    return O, U


def _snap(quads: np.ndarray, scores: np.ndarray, M: MaskInfo, p: dict):
    nq = len(quads)
    out, snapped = quads.copy(), np.zeros(nq, dtype=bool)
    if nq == 0 or M.n == 0:
        return out, snapped
    O, _ = _coverage(quads, M, draw_order=np.argsort(scores, kind="stable"))
    for j in range(nq):
        col = O[:, j]
        tot = col.sum()
        if tot <= 0:
            continue
        c = int(np.argmax(col))
        if tot - col[c] > 0.05 * tot:                      # quad spans several components
            continue
        if col[c] < p["snap_cov"] * M.area[c]:             # component not (mostly) covered by this quad
            continue
        if O[c].sum() - col[c] > p["snap_other"] * M.area[c]:   # another kept quad sits on the component
            continue
        x, y, w, h = (int(v) for v in M.bbox[c])
        lim = np.zeros((h, w), dtype=np.uint8)
        _fill(lim, _offset(quads[j], p["snap_dil"]), 1, x, y)
        region = M.crop(c) & (lim > 0)
        if region.sum() < 4:
            continue
        q = common.quad_from_mask(region)
        if q is None:
            continue
        q = common.order_quad(q + (x, y))
        if common.poly_iou(q, quads[j]) < p["snap_min_iou"]:
            continue
        out[j], snapped[j] = q, True
    return out, snapped


def _split_strip(q: np.ndarray, a_px: float, med_area: float, med_aspect: float, p: dict) -> list:
    """Evenly split a recovered strip of ~k modules along its long axis (conservative)."""
    ratio = a_px / max(med_area, 1e-9)
    k = int(round(ratio))
    if k < 2 or k > p["rec_split_max"] or abs(ratio - k) > p["rec_split_tol"]:
        return [q]
    q = common.order_quad(q)
    if np.linalg.norm(q[1] - q[0]) >= np.linalg.norm(q[3] - q[0]):
        A0, A1, B0, B1 = q[0], q[1], q[3], q[2]
    else:
        A0, A1, B0, B1 = q[0], q[3], q[1], q[2]
    pieces = []
    for i in range(k):
        t0, t1 = i / k, (i + 1) / k
        pieces.append(common.order_quad(np.array([A0 + t0 * (A1 - A0), A0 + t1 * (A1 - A0),
                                                  B0 + t1 * (B1 - B0), B0 + t0 * (B1 - B0)])))
    L, S = _sides(pieces[0])
    if abs(math.log((L / S) / max(med_aspect, 1e-6))) > math.log(1.5):
        return [q]
    return pieces


def _recover(quads: np.ndarray, M: MaskInfo, p: dict) -> list:
    if M.n == 0:
        return []
    areas = _quad_area(quads)
    if len(quads):
        med_area = float(np.median(areas))
        med_aspect = float(np.median([_sides(q)[0] / _sides(q)[1] for q in quads]))
        thr = max(p["rec_min_px"], p["rec_min_area_rel"] * med_area)
    elif p["rec_empty"]:
        med_area, med_aspect, thr = 0.0, 1.0, p["rec_min_px"]
    else:
        return []
    _, U = _coverage(quads, M)
    bb = _quad_bboxes(quads)
    ex_poly = _polys(quads) if len(quads) else np.zeros(0, dtype=object)      # emitted quads (conflict checks)
    ex_area = areas
    ex_tree = shapely.STRtree(ex_poly) if len(quads) else None
    adds = []
    mg = int(max(0, round(p["rec_margin"])))
    ko = int(max(0, round(p["rec_open"])))
    for c in np.argsort(-M.area, kind="stable"):
        if M.area[c] < thr or U[c] >= p["rec_cov"] * M.area[c]:
            continue
        x, y, w, h = (int(v) for v in M.bbox[c])
        cover = np.zeros((h, w), dtype=np.uint8)
        if len(quads):
            hit = (bb[:, 0] < x + w) & (bb[:, 2] >= x) & (bb[:, 1] < y + h) & (bb[:, 3] >= y)
            for j in np.flatnonzero(hit):
                _fill(cover, quads[j], 1, x, y)
            if mg > 0:
                cover = cv2.dilate(cover, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * mg + 1, 2 * mg + 1)))
        res = (M.crop(c) & (cover == 0)).astype(np.uint8)
        if ko > 1:
            res = cv2.morphologyEx(res, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (ko, ko)))
        n2, lab2, st2, _ = cv2.connectedComponentsWithStats(res, connectivity=8)
        for r in range(1, n2):
            a = float(st2[r, 4])
            if a < thr:
                continue
            rx, ry, rw, rh = (int(v) for v in st2[r, :4])
            q = common.quad_from_mask(lab2[ry:ry + rh, rx:rx + rw] == r)
            if q is None:
                continue
            q = common.order_quad(q + (x + rx, y + ry))
            qa = common.poly_area(q)
            if qa <= 0 or a / qa < p["rec_fill"]:
                continue
            pieces = _split_strip(q, a, med_area, med_aspect, p) if (p["rec_split"] and med_area > 0) else [q]
            for pc in pieces:
                if _rec_conflict(pc, ex_poly, ex_area, ex_tree, adds, p):
                    continue
                adds.append(pc)
                if len(adds) >= p["rec_max_add"]:
                    return adds[: int(p["rec_max_add"])]
    return adds


def _rec_conflict(q: np.ndarray, ex_poly, ex_area, ex_tree, adds: list, p: dict) -> bool:
    """True if a recovered quad overlaps the emitted quads / earlier recovered quads too much: > rec_max_overlap of
    its own area covered, or > rec_max_contain of one of them inside it."""
    g = shapely.Polygon(q)
    if not g.is_valid:
        g = g.buffer(0)
    ga = g.area
    if ga <= 0:
        return True
    others, oarea = [], []
    if ex_tree is not None:
        for j in ex_tree.query(g, predicate="intersects"):
            others.append(ex_poly[int(j)])
            oarea.append(ex_area[int(j)])
    for q2 in adds:
        g2 = shapely.Polygon(q2)
        if g2.intersects(g):
            others.append(g2)
            oarea.append(g2.area)
    if not others:
        return False
    inter = shapely.intersection(g, np.array(others, dtype=object))
    ia = shapely.area(inter)
    if (ia / np.maximum(np.asarray(oarea, dtype=np.float64), 1e-9) > p["rec_max_contain"]).any():
        return True
    return float(shapely.area(shapely.union_all(inter))) / ga > p["rec_max_overlap"]


# ----------------------------------------------------------------------------- h) reasons
def _probs_key(d: dict | None):
    if not d:
        return None
    return tuple(sorted((str(k), round(float(v), 4)) for k, v in d.items()))


def _cw_key(cw) -> tuple | None:
    """Hashable form of a cause-weight dict restricted to known clusters (None / {} -> None)."""
    if not cw:
        return None
    return tuple(sorted((str(k), round(float(v), 6)) for k, v in dict(cw).items()))


def _mbr_opts(p: dict):
    """(pool, blend, cause-weight key) of the MBR scoring in force for these resolved params."""
    b = p.get("mbr_blend")
    return p["mbr_pool"], (None if b is None else round(float(b), 6)), _cw_key(p.get("mbr_cause_weights"))


@lru_cache(maxsize=65536)
def _mbr(probs_key, label: str, pool: str, blend=None, cw_key=None) -> str:
    import reasonbank as rb
    cids = set(rb.clusters_for(label))
    cw = {k: v for k, v in cw_key if k in cids} if cw_key else None
    probs = dict(probs_key) if probs_key else rb.prior(label)
    try:
        return rb.mbr_select(probs, label, pool=pool, blend=blend, cause_weights=cw or None)[0]
    except KeyError:                                      # probs over clusters of another bank version
        return rb.mbr_select(rb.prior(label), label, pool=pool, blend=blend, cause_weights=cw or None)[0]


@lru_cache(maxsize=64)
def const_reason(label: str, kind: str, pool: str = "all", blend=None, cw_key=None) -> str:
    """'prior': MBR sentence under the label prior; 'harmonic': sentence maximising the harmonic mean of its
    per-cause scores (cliff-safe constant hedge), both under the MBR scoring matrix (blend)."""
    import reasonbank as rb
    if kind == "prior":
        return _mbr(_probs_key(rb.prior(label)), label, pool, blend, cw_key)
    cands, _, M = rb.mbr_table(label, pool, blend=blend)
    Mc = np.where(M > 1e-6, M, np.nan)
    H = M.shape[1] / np.nansum(1.0 / Mc, axis=1)
    H[np.isnan(Mc).any(axis=1)] = -np.inf
    return cands[int(np.argmax(H))]


@lru_cache(maxsize=64)
def _medoid(cause: str) -> str:
    import reasonbank as rb
    return rb.medoid(cause)


def _argmax_cause(d: dict | None, label: str) -> str:
    import reasonbank as rb
    if d:
        cids = set(rb.clusters_for(label))
        dd = {k: v for k, v in d.items() if k in cids}
        if dd:
            return max(sorted(dd), key=lambda k: dd[k])
    pr = rb.prior(label)
    return max(sorted(pr), key=lambda k: pr[k])


def choose_reason(i: int, C: Cands, label: str, p: dict):
    """-> (reason, source, cause_probs used)"""
    mode = p["reason_mode"]
    pool, blend, cwk = _mbr_opts(p)
    c3, c4 = C.cause3[i] if C.cause3 else None, C.cause4[i] if C.cause4 else None
    best_probs = c4 or c3
    if mode == "stage4" and C.reason4 and C.reason4[i]:
        return C.reason4[i], "stage4", best_probs
    if mode == "mbr4" and c4:
        return _mbr(_probs_key(c4), label, pool, blend, cwk), "mbr4", c4
    if mode == "medoid_argmax":
        return _medoid(_argmax_cause(best_probs, label)), "medoid_argmax", best_probs
    if mode == "const_prior":
        return const_reason(label, "prior", pool, blend, cwk), "const_prior", best_probs
    if mode == "const_harmonic":
        return const_reason(label, "harmonic", pool, blend), "const_harmonic", best_probs
    # stage3_mbr, or fallback of stage4/mbr4 when the candidate has no Stage-4 row
    if c3:
        return _mbr(_probs_key(c3), label, pool, blend, cwk), "stage3_mbr", c3
    if c4:
        return _mbr(_probs_key(c4), label, pool, blend, cwk), "mbr4", c4
    return const_reason(label, "prior", pool, blend, cwk), "prior", None


# ----------------------------------------------------------------------------- output validation
def finalize_quad(q, W: float, H: float, clip: bool):
    """-> valid ordered (4,2) quad or None."""
    q = np.asarray(q, dtype=np.float64).reshape(-1, 2)
    if not np.isfinite(q).all():
        return None
    if clip:
        q = np.column_stack([np.clip(q[:, 0], 0.0, W), np.clip(q[:, 1], 0.0, H)])
    q = common.order_quad(q) if len(q) == 4 else common.quad_from_points(q)
    g = shapely.Polygon(q)
    if g.is_valid and g.area >= 1.0:
        return q
    r = common.order_quad(cv2.boxPoints(cv2.minAreaRect(q.astype(np.float32))).astype(np.float64))
    g = shapely.Polygon(r)
    return r if g.is_valid and g.area >= 1.0 else None


def _round_pts(q: np.ndarray, nd: int) -> list:
    return [[round(float(x), nd), round(float(y), nd)] for x, y in q]


# ----------------------------------------------------------------------------- main entry
def decide(image_candidates_df, mask, params: dict, mod: str, return_meta: bool = False):
    """One image: candidates (+ Stage-3/4 columns) -> submission objects. See module docstring."""
    C = image_candidates_df if isinstance(image_candidates_df, Cands) else prepare_candidates(image_candidates_df, mod)
    M = as_mask_info(mask)
    p = resolve_params(params, mod)
    anom_label = common.ANOM[mod]
    W, H = common.IMG_WH[mod]
    if M is not None:
        H, W = M.shape

    # a) scores
    s_panel, s_anom = compute_scores(C, p)
    s_mod = np.maximum(s_panel, s_anom)

    # b) keep
    keep = np.ones(len(C), dtype=bool)
    if p["keep"]:
        keep &= s_mod >= p["t_keep"]
    if p["mask_filter"]:
        keep &= C.feat["mask_frac"] >= p["t_mask"]
    idx = np.flatnonzero(keep)
    idx = idx[np.lexsort((C.cand_id[idx], -s_mod[idx]))]          # score desc, ties by cand_id
    quads = C.quads[idx].copy()

    # c) duplicate suppression
    if len(idx) > 1 and (p["nms"] or p["union_cover"]):
        sel = _nms(quads, _quad_area(quads), p)
        idx, quads = idx[sel], quads[sel]

    kind = ["det"] * len(idx)
    # d) mask snapping
    if p["snap"] and M is not None and len(idx):
        quads, snapped = _snap(quads, s_mod[idx], M, p)
        kind = ["snap" if s else "det" for s in snapped]

    # g) labels (+ g' v2 rescue, + mutual exclusion)
    is_anom = s_anom[idx] >= p["t_anom"]
    rescued = np.zeros(len(idx), dtype=bool)
    v2r = v2rk = None
    if p["v2_rescue"] and mod == "IR" and len(idx):
        rescued, v2r, v2rk = v2_rescue_mask(C, idx, s_anom, is_anom, p)
        is_anom |= rescued
    deg = s_mod[idx] if p["degrade"] == "module" else s_panel[idx]
    is_panel = (~is_anom) & (deg >= p["t_panel"])
    if p["mutex"] and is_anom.any() and is_panel.any():
        P = _polys(quads)
        ai, pi = np.flatnonzero(is_anom), np.flatnonzero(is_panel)
        inter = shapely.area(shapely.intersection(P[pi][:, None], P[ai][None, :]))
        ar = _quad_area(quads)
        iou = inter / np.maximum(ar[pi][:, None] + ar[ai][None, :] - inter, 1e-9)
        cont = inter / np.maximum(ar[pi][:, None], 1e-9)
        drop = ((iou > p["t_excl"]) | (cont > 0.6)).any(axis=1)
        is_panel[pi[drop]] = False
    elif not p["mutex"]:
        is_panel = deg >= p["t_panel"]                      # anomalies are emitted twice (ablation)

    # e) recovery (against every quad that will be emitted)
    rec = []
    if p["recover"] and M is not None:
        rec = _recover(quads[is_anom | is_panel], M, p)
        if rec and p["mutex"] and is_anom.any():         # recovered panels obey the anomaly mutex too
            R = np.stack(rec)
            A = quads[is_anom]
            inter = shapely.area(shapely.intersection(_polys(R)[:, None], _polys(A)[None, :]))
            ra, aa = _quad_area(R), _quad_area(A)
            iou = inter / np.maximum(ra[:, None] + aa[None, :] - inter, 1e-9)
            cont = inter / np.maximum(ra[:, None], 1e-9)
            drop = ((iou > p["t_excl"]) | (cont > 0.6)).any(axis=1)
            rec = [r for r, d in zip(rec, drop) if not d]

    # f) dilation + h) reasons + output
    objs, meta = [], []
    clip, nd = bool(p["clip_to_image"]), int(p["round"])

    def _emit(q, label, score, extra, reason=None):
        off = (p["off_mask_px"] if extra["kind"] in ("snap", "rec") else p["off_px"])
        if p["dilate"]:
            q = _offset(q, off + p["off_rel"] * math.sqrt(max(common.poly_area(q), 0.0)))
        q = finalize_quad(q, W, H, clip)
        if q is None:
            return
        o = {"label": label, "points": _round_pts(q, nd)}
        if reason is not None:
            o["reason"] = reason
        objs.append(o)
        meta.append({"score": float(score), **extra})

    for t, i in enumerate(idx):
        base = {"cand_id": int(C.cand_id[i]), "kind": kind[t], "s_panel": float(s_panel[i]),
                "s_anom": float(s_anom[i])}
        if is_anom[t]:
            reason, src, probs = choose_reason(int(i), C, anom_label, p)
            ex = {**base, "reason_src": src, "cause_probs": probs, "rescued": bool(rescued[t])}
            if v2r is not None:
                ex.update(v2_r=None if not np.isfinite(v2r[t]) else float(v2r[t]), v2_rank=int(v2rk[t]))
            _emit(quads[t], anom_label, 10.0 + s_anom[i], ex, reason)
        if is_panel[t]:
            _emit(quads[t], "solar_panel", s_mod[i], base)
    for q in rec:
        _emit(q, "solar_panel", -1.0, {"cand_id": -1, "kind": "rec", "s_panel": 0.0, "s_anom": 0.0})

    # cap (anomalies first, then by score) and stable output order
    order = sorted(range(len(objs)), key=lambda k: -meta[k]["score"])[: int(p["max_objects"])]
    objs, meta = [objs[k] for k in order], [meta[k] for k in order]
    return (objs, meta) if return_meta else objs


# ----------------------------------------------------------------------------- dataset-level post-processing
def cluster_of_sentence(sentence: str, label: str, allow_live: bool = False) -> str | None:
    """Cluster a bank sentence scores best on (argmax of its S row). Non-bank sentences -> None, or (allow_live)
    the cluster of the nearest train sentence by live BERTScore (reasonbank.cause_of_reason; may use the GPU)."""
    import reasonbank as rb
    b = rb.load_bank()
    i = b["cand_index"].get((sentence or "").strip())
    cids = rb.clusters_for(label)
    if i is None:
        if not allow_live or not (sentence or "").strip():
            return None
        return rb.cause_of_reason(sentence, label)
    cols = [b["cluster_index"][c] for c in cids]
    return cids[int(np.argmax(b["S"][i, cols]))]


@lru_cache(maxsize=16)
def best_sentence(cause: str) -> str:
    """Sentence used to guarantee coverage of a cause: the bank's robust best (max leave-one-out score)."""
    import reasonbank as rb
    c = rb.load_bank()["clusters"][cause]
    return c.get("robust_best") or c["medoid"]


def enforce_cause_coverage(preds: dict, metas: dict, min_per_cause: int, min_p: float = 0.0) -> dict:
    """Reason re-assignment for cause coverage: every cause cluster is emitted on >= N anomaly objects where possible.
    For a cluster with fewer emissions, the kept anomalies (of its label) with the highest p(cluster) >= min_p whose
    current cluster is not itself at/below N get that cluster's best sentence. Mutates copies; returns
    {'preds': ..., 'changes': [...], 'counts_before': ..., 'counts_after': ...}.
    NOTE: this does NOT guard the F1_TEXT cliff - the cliff conditions depend on which GT anomalies are MATCHED (label
    + geometry) and every bank sentence scores > 0.29 on every cluster of its label, so m_k <= 0 cannot occur.  It only
    moves sentences between clusters; stage5_search keeps it for cliff_safe only if the OOF objective and the subset
    p10 do not drop (step_variants)."""
    import reasonbank as rb
    preds = copy.deepcopy(preds)
    N = int(min_per_cause)
    min_p = float(min_p)
    changes, before, after = [], {}, {}
    for label in rb.ANOMALY_LABELS:
        cids = rb.clusters_for(label)
        items = []                                        # (key, obj index, current cluster, probs)
        for k, objs in preds.items():
            for j, o in enumerate(objs):
                if o["label"] != label:
                    continue
                m = metas[k][j] if k in metas and j < len(metas[k]) else {}
                pr = m.get("cause_probs") or rb.prior(label)
                items.append([k, j, cluster_of_sentence(o.get("reason", ""), label), pr])
        cnt = {c: sum(it[2] == c for it in items) for c in cids}
        before.update(cnt)
        for c in sorted(cids, key=lambda c: cnt[c]):
            need = N - cnt[c]
            if need <= 0:
                continue
            pool = sorted((it for it in items if it[2] != c and (it[2] is None or cnt.get(it[2], 0) > N)
                           and float(it[3].get(c, 0.0)) >= min_p),
                          key=lambda it: -float(it[3].get(c, 0.0)))
            for it in pool:                               # scan the whole pool: donors may drop to N on the way
                if need <= 0:
                    break
                k, j, old, pr = it
                if old is not None and cnt[old] <= N:
                    continue
                preds[k][j]["reason"] = best_sentence(c)
                if old is not None:
                    cnt[old] -= 1
                cnt[c] += 1
                need -= 1
                it[2] = c
                changes.append({"key": k, "obj": j, "from": old, "to": c, "p": float(pr.get(c, 0.0))})
        after.update(cnt)
    return {"preds": preds, "changes": changes, "counts_before": before, "counts_after": after}
