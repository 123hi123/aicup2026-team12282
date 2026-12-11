# -*- coding: utf-8 -*-
"""Stage 5 decision function of plan_v2 (SCHEMAS_V2.md sections 9.2 - 9.4): one image view -> submission objects.

    objs = decide(image_df | Cands2, mask, params, domain)              # [{label, points, reason?}, ...]
    objs, meta = decide(..., return_meta=True)                           # + per-object provenance / scores

Pure function of (the candidates of ONE (key, view) merged with the Stage-3 / Stage-4 columns by
s5v2_engine.load_split, the image's foreground mask, a params dict, the domain EO | IR_gray | IR_pseudo). No IO
except the memoised lookup of checkpoints/corner_refiner/consensus_{MOD}.json (default / allowed geometry source)
and the memoised sentence bank of the v1 reason fallbacks.

Fork of v1 stage5_decide.decide; pipeline order unchanged:
  scores -> keep -> dedupe -> snap -> labels (threshold | anti-veto gate) -> rescue -> recover -> dilate -> reasons
What differs from v1:
  * params are per DOMAIN: {"version": 2, "global", "EO", "IR_gray", "IR_pseudo"} (resolve_params);
  * geometry source `geom_src`: mean = poly_mean (v1 geometry), consensus = poly, edge = poly_er;
  * EO: v1 compute_scores unchanged (on the inherited v1 EO signals);
  * IR: anomaly score s_fuse = normalised simplex fusion of [f_anom_seg, f_anom_obb, f_anom_obbg, p_vis_cal,
    p_anom_cal, u3, p_tab_cal] over the AVAILABLE signals; anti-veto gate
    gate_fire = gate and #{f_anom_* >= g_t_det} >= g_k and u3 >= g_u   (no classifier term);
    is_anom = s_fuse >= t_anom or gate_fire; the panel score also takes f_panel_obbg (w_panel_obbg);
  * IR dual-condition rescue (section 9.4) instead of the v1 ECDF rescue: no classifier output involved;
  * `snap_span` replaces the hard-coded 0.95 of v1 `_snap`.
"""
from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import shapely

import v2common as V

import stage5_decide as D1  # noqa: E402  (v1, read-only; imported AFTER v2common - rule R2)

C = V.C

# v1 pieces re-exported for the other Stage-5 modules (WP-G / WP-H import them from here or from v1 directly)
MaskInfo = D1.MaskInfo
as_mask_info = D1.as_mask_info
finalize_quad = D1.finalize_quad
choose_reason = D1.choose_reason
const_reason = D1.const_reason
v2_rank = D1.v2_rank


def cluster_of_sentence(sentence: str, label: str) -> str | None:
    """v1 cluster_of_sentence with allow_live=False ALWAYS (rule R10: the live BERTScore path defaults to cuda)."""
    return D1.cluster_of_sentence(sentence, label, allow_live=False)


# ----------------------------------------------------------------------------- parameters
GEOM_COLS = {"mean": "poly_mean", "consensus": "poly", "edge": "poly_er"}
# simplex fusion of section 9.3: (weight param, signal column), in the order x1..x7 of the contract
FUSE = (("w_seg", "f_anom_seg"), ("w_obb", "f_anom_obb"), ("w_obbg", "f_anom_obbg"), ("w_vis", "p_vis_cal"),
        ("w_cls", "p_anom_cal"), ("w_u3", "u3"), ("w_tab", "p_tab_cal"))
FUSE_W = tuple(w for w, _ in FUSE)
DET_SIGNALS = ("f_anom_seg", "f_anom_obb", "f_anom_obbg")           # the localisers counted by the gate
CLS_SIGNALS = ("p_vis_cal", "p_anom_cal", "p_tab_cal")
# every per-candidate v2 signal decide() reads (NaN = unavailable)
SIGNALS = tuple(s for _, s in FUSE) + ("f_panel_obbg", "v3_zmax", "v3_n_nb", "v3_d95_n", "u3_d99", "v3_score")
_ZERO_FILL = set(DET_SIGNALS) | {"f_panel_obbg"}   # detector supports: a NaN in an existing column means "no support"

GATE_KEYS = ("g_k", "g_t_det", "g_u")
RESCUE_KEYS = ("r_z", "r_d95n", "r_u", "r_rank", "r_det")

_IR_DEFAULTS = {
    "geom_src": None,               # None -> consensus_IR.json["geom_src"] (resolve_params)
    "w_seg": 0.15, "w_obb": 0.2, "w_obbg": 0.2, "w_vis": 0.15, "w_cls": 0.15, "w_u3": 0.15, "w_tab": 0.0,
    "w_panel_obbg": 1.0,            # panel score: the pure-gray localiser next to seg / obb (v1 had two branches)
    "t_anom": 0.5,
    "gate": True, "g_k": 2, "g_t_det": 0.25, "g_u": 0.95,
    "rescue": False, "r_z": 8.0, "r_d95n": 0.75, "r_u": 0.98, "r_rank": 2, "r_det": 0.0, "r_min_nb": 3,
    "snap_span": 0.95,
    "v2_rescue": False,             # the v1 ECDF rescue does not exist in v2 (its columns are not loaded)
}
V2_DEFAULTS = {
    "EO": {"geom_src": None, "snap_span": 0.95, "w_panel_obbg": 0.0, "gate": False, "rescue": False},
    "IR_gray": dict(_IR_DEFAULTS),
    "IR_pseudo": dict(_IR_DEFAULTS),
}
GLOBAL_V2 = {"geom_strict": True}   # False: geom_src outside geom_allowed is accepted (report ablations only)
# v1 per-modality keys that have no effect in an IR domain of v2 (kept out of the written IR parameter sets)
V1_ONLY_IR = ("score_mode", "w_anom_seg", "use_cls", "anom_w", "w_cls_convnext", "anom_mode", "v2_rescue",
              "v2_u_zknn_min", "v2_u_dself_min", "v2_rank_max", "v2_min_anom")


def consensus_path(mod: str):
    return V.CKPT / "corner_refiner" / f"consensus_{mod}.json"


@lru_cache(maxsize=4)
def consensus_info(mod: str) -> dict:
    """{"geom_allowed": [...], "geom_src": str, "path": str | None} of checkpoints/corner_refiner/consensus_{MOD}.json
    (written by S2_corner_study). Without the file (unit tests, ad-hoc calls) every source is allowed and the
    default is `consensus`; s5v2_search refuses to run without it."""
    if mod not in C.MODS:
        raise ValueError(f"mod must be one of {C.MODS}, got {mod!r}")
    p = consensus_path(mod)
    if not p.exists():
        return {"geom_allowed": list(GEOM_COLS), "geom_src": "consensus", "path": None}
    d = V.read_json(p)
    allowed, src = d.get("geom_allowed"), d.get("geom_src")
    if not isinstance(allowed, list) or not allowed or any(a not in GEOM_COLS for a in allowed):
        raise ValueError(f"{p}: geom_allowed must be a non-empty subset of {list(GEOM_COLS)}, got {allowed!r} "
                         f"(re-run S2_corner_study)")
    if src not in allowed:
        raise ValueError(f"{p}: geom_src {src!r} is not in geom_allowed {allowed} (re-run S2_corner_study)")
    return {"geom_allowed": [str(a) for a in allowed], "geom_src": str(src), "path": str(p)}


def check_geom_src(geom_src, allowed, where: str = "") -> str:
    """Raise ValueError unless `geom_src` is a known geometry source listed in `allowed`; returns it."""
    if geom_src not in GEOM_COLS:
        raise ValueError(f"geom_src must be one of {list(GEOM_COLS)}, got {geom_src!r}{where}")
    if geom_src not in allowed:
        raise ValueError(f"geom_src {geom_src!r} is not allowed{where}: the corner study permits {list(allowed)} "
                         f"(consensus_*.json geom_allowed; set global.geom_strict=false only for ablations)")
    return geom_src


def default_params() -> dict:
    """Full default parameter set (all three domains, explicit values; geom_src left to the consensus files)."""
    out = {"version": 2, "global": {**D1.DEFAULT_GLOBAL, **GLOBAL_V2}}
    for d in V.DOMAINS:
        m = {**D1.DEFAULT_MOD, **D1.MOD_OVERRIDES.get(V.mod_of(d), {}), **V2_DEFAULTS[d]}
        if d != "EO":
            for k in V1_ONLY_IR:
                m.pop(k, None)
        out[d] = m
    return out


def resolve_params(params: dict | None, domain: str) -> dict:
    """Flat effective parameters of one domain. Layers: v1 DEFAULT_GLOBAL, v1 DEFAULT_MOD, v1
    MOD_OVERRIDES[mod_of(domain)], V2_DEFAULTS[domain], params["global"], params[domain]. `geom_src` None is
    replaced by consensus_{MOD}.json["geom_src"]; a source outside geom_allowed raises (global.geom_strict)."""
    mod = V.mod_of(domain)
    params = params or {}
    if "IR" in params and not ("IR_gray" in params or "IR_pseudo" in params):
        raise ValueError("resolve_params: got a v1 parameter set (key 'IR'); v2 parameters are per domain "
                         "(EO / IR_gray / IR_pseudo, version 2)")
    p = {**D1.DEFAULT_GLOBAL, **GLOBAL_V2, **D1.DEFAULT_MOD, **D1.MOD_OVERRIDES.get(mod, {}), **V2_DEFAULTS[domain]}
    p.update(params.get("global") or {})
    p.update(params.get(domain) or {})
    info = consensus_info(mod)
    if p.get("geom_src") is None:
        p["geom_src"] = info["geom_src"]
    check_geom_src(p["geom_src"], info["geom_allowed"] if p.get("geom_strict", True) else list(GEOM_COLS),
                   f" (domain {domain})")
    p["lr"] = (params.get("lr") or {}).get(mod) if mod == "EO" else None     # v1 'learned' EO scorers, if any
    p["domain"] = domain
    return p


def params_signature(params: dict, domain: str) -> str:
    """Canonical string of everything that influences decide() for `domain` (evaluator cache key)."""
    return json.dumps(resolve_params(params, domain), sort_keys=True, default=float)


def fuse_weights(p: dict) -> dict:
    """Normalised fusion weights {signal column: w} of resolved IR params (reporting)."""
    w = np.array([max(0.0, float(p.get(k, 0.0))) for k in FUSE_W])
    if w.sum() <= 0:
        w = np.ones(len(FUSE))
    return {s: round(float(x), 4) for (_, s), x in zip(FUSE, w / w.sum())}


# ----------------------------------------------------------------------------- candidates
@dataclass
class Cands2(D1.Cands):
    """v1 Cands (quads = the `poly` column = consensus geometry) + the v2 signals of one (key, view)."""
    domain: str = "EO"
    geom: dict = field(default_factory=dict)       # geom_src -> (n, 4, 2) quads
    has_geom: dict = field(default_factory=dict)   # geom_src -> the column exists in the table
    sig: dict = field(default_factory=dict)        # SIGNALS -> float64 array (NaN = unavailable)
    rsn_src: list = field(default_factory=list)    # reason_mbr.reason_src per candidate (None = no Stage-4 row)
    vlm_src: list = field(default_factory=list)    # reason_mbr.vlm_src
    xm_e: list = field(default_factory=list)       # reason_mbr.xm_e (bool | None)


def _opt_str(v):
    return v if isinstance(v, str) and v else None


def _opt_bool(v):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return None
    try:
        if v is not True and v is not False and np.isnan(v):       # pandas NA / numpy nan scalars
            return None
    except (TypeError, ValueError):
        pass
    return bool(v)


def prepare_candidates(df, domain: str) -> Cands2:
    """DataFrame (rows of ONE (key, view), s5v2_engine.load_split columns) -> Cands2. Accepts None / empty.
    Missing optional columns are 'unavailable' (NaN): the fusion renormalises over what exists."""
    mod = V.mod_of(domain)
    base = D1.prepare_candidates(df, mod)
    n = len(base)
    kw = {f.name: getattr(base, f.name) for f in dataclasses.fields(D1.Cands)}
    cols = set(df.columns) if n else set()
    geom, has = {"consensus": base.quads}, {"consensus": True}
    polys = df["poly"].tolist() if n else []
    for src, col in (("mean", "poly_mean"), ("edge", "poly_er")):
        has[src] = col in cols
        if not has[src]:
            geom[src] = base.quads
            continue
        q = base.quads.copy()
        for i, (s, s0) in enumerate(zip(df[col].tolist(), polys)):
            if isinstance(s, str):
                if s != s0:
                    q[i] = D1._as_quad(s)
            elif s is not None and not (isinstance(s, float) and math.isnan(s)):
                q[i] = D1._as_quad(s)                    # array-like polygon
        geom[src] = q
    sig = {}
    for name in SIGNALS:
        if name in cols:
            v = df[name].to_numpy(dtype=np.float64, na_value=np.nan)
            sig[name] = np.where(np.isfinite(v), v, 0.0) if name in _ZERO_FILL else np.where(np.isfinite(v), v, np.nan)
        else:
            sig[name] = np.full(n, np.nan)
    rsn_src = [_opt_str(v) for v in df["rsn_src"].tolist()] if "rsn_src" in cols else [None] * n
    vlm_src = [_opt_str(v) for v in df["vlm_src"].tolist()] if "vlm_src" in cols else [None] * n
    xm_e = [_opt_bool(v) for v in df["xm_e"].tolist()] if "xm_e" in cols else [None] * n
    return Cands2(**kw, domain=domain, geom=geom, has_geom=has, sig=sig, rsn_src=rsn_src, vlm_src=vlm_src, xm_e=xm_e)


# ----------------------------------------------------------------------------- a) scores (IR domains)
def fuse_scores(Cd: Cands2, p: dict) -> np.ndarray:
    """s_fuse = sum_i w_i x_i / sum_i w_i over the AVAILABLE (finite) signals of each candidate; weights are
    clipped at 0 (all zero -> equal weights). A candidate with no available weighted signal scores 0."""
    n = len(Cd)
    w = np.array([max(0.0, float(p.get(k, 0.0))) for k in FUSE_W], dtype=np.float64)
    if w.sum() <= 0:
        w = np.ones(len(FUSE))
    num, den = np.zeros(n), np.zeros(n)
    for wi, (_, s) in zip(w, FUSE):
        if wi <= 0:
            continue
        x = Cd.sig[s]
        ok = np.isfinite(x)
        num += np.where(ok, wi * x, 0.0)
        den += np.where(ok, wi, 0.0)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)


def det_count(Cd: Cands2, t_det: float) -> np.ndarray:
    """n_det = number of localisers in {seg, obb, obbg} with f_anom_* >= t_det."""
    n_det = np.zeros(len(Cd), dtype=np.int64)
    for s in DET_SIGNALS:
        x = Cd.sig[s]
        n_det += (np.isfinite(x) & (x >= t_det)).astype(np.int64)
    return n_det


def panel_scores_ir(Cd: Cands2, p: dict) -> np.ndarray:
    """v1 weighted panel score + the pure-gray branch (w_panel_obbg). With w_panel_obbg = 0 it equals the v1 value
    bit for bit."""
    f = Cd.feat
    w = np.clip(np.array([p["w_panel_seg"], p["w_panel_obb"], p["w_vote"], p["w_max_panel"]], dtype=np.float64),
                0, None)
    wg = max(0.0, float(p.get("w_panel_obbg", 0.0)))
    if w.sum() + wg <= 0:
        w, wg = np.ones(4), 0.0
    s = w[0] * f["f_panel_seg"] + w[1] * f["f_panel_obb"] + w[2] * f["f_vote"] + w[3] * f["f_max_panel"]
    if wg > 0:
        s = s + wg * np.nan_to_num(Cd.sig["f_panel_obbg"], nan=0.0)
        return s / (w.sum() + wg)
    return s / w.sum()


def compute_scores(Cd: Cands2, p: dict):
    """-> (s_panel, s_anom, n_det, gate_fire). EO: v1 compute_scores unchanged, no gate. IR: section 9.3."""
    n = len(Cd)
    if n == 0:
        z = np.zeros(0)
        return z, z, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=bool)
    if V.mod_of(p["domain"]) == "EO":
        s_panel, s_anom = D1.compute_scores(Cd, p)
        return s_panel, s_anom, np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool)
    s_panel = panel_scores_ir(Cd, p)
    s_fuse = fuse_scores(Cd, p)
    n_det = det_count(Cd, float(p["g_t_det"]))
    gate_fire = np.zeros(n, dtype=bool)
    if p["gate"]:
        u3 = Cd.sig["u3"]
        gate_fire = (n_det >= int(p["g_k"])) & np.isfinite(u3) & (u3 >= float(p["g_u"]))
    return s_panel, s_fuse, n_det, gate_fire


# ----------------------------------------------------------------------------- g') dual-condition rescue (9.4)
def rescue_static(Cd: Cands2, p: dict) -> np.ndarray:
    """bool over ALL candidates: every rescue condition that does not depend on the other quads of the image
      v3_zmax >= r_z and v3_n_nb >= r_min_nb          (neighbour-relative; impossible on 2-module images)
      v3_d95_n >= r_d95n and u3_d99 >= r_u            (the module's own, domain-normalised rise)
      max(f_anom_seg, f_anom_obb, f_anom_obbg) >= r_det, and a finite v3_score.
    No classifier output is involved; a missing value fails its condition. When no candidate of an image passes,
    the rescue cannot change that image (s5v2_engine uses this to skip re-evaluations of the rescue grid)."""
    def ge(name, thr):
        x = Cd.sig[name]
        return np.isfinite(x) & (x >= thr)
    det = np.zeros(len(Cd))
    for s in DET_SIGNALS:
        det = np.maximum(det, np.nan_to_num(Cd.sig[s], nan=0.0))
    return (np.isfinite(Cd.sig["v3_score"]) & ge("v3_zmax", float(p["r_z"])) & ge("v3_n_nb", float(p["r_min_nb"]))
            & ge("v3_d95_n", float(p["r_d95n"])) & ge("u3_d99", float(p["r_u"])) & (det >= float(p["r_det"])))


def rescue_mask(Cd: Cands2, idx: np.ndarray, is_anom: np.ndarray, p: dict):
    """-> (rescue bool over idx, v3_score over idx, rank of v3_score among ALL of idx - reported as meta v2_rank).
    Only kept, de-duplicated, non-anomaly quads are eligible. The rule's rank is the v1 v2_rank of v3_score among
    those NON-ANOMALY quads (a duplicate of a hot module cannot push it down the ranking, and a hotspot that the
    fusion already found does not use up a rank): promote iff rescue_static and rank <= r_rank (0 = no limit)."""
    vs = Cd.sig["v3_score"][idx]
    na = ~np.asarray(is_anom, dtype=bool)
    m = na & rescue_static(Cd, p)[idx]
    if int(p["r_rank"]) > 0 and m.any():
        rank = np.full(len(idx), len(idx) + 1, dtype=np.int64)
        rank[na] = D1.v2_rank(vs[na])
        m &= rank <= int(p["r_rank"])
    return m, vs, D1.v2_rank(vs)


# ----------------------------------------------------------------------------- d) mask snapping (fork: snap_span)
def _snap(quads: np.ndarray, scores: np.ndarray, M: MaskInfo, p: dict):
    """v1 `_snap` with the minimum share of the quad's mask pixels on ONE component as a parameter (snap_span;
    v1 hard-coded 0.95)."""
    nq = len(quads)
    out, snapped = quads.copy(), np.zeros(nq, dtype=bool)
    if nq == 0 or M.n == 0:
        return out, snapped
    span = float(p.get("snap_span", 0.95))
    spill = 0.05 if abs(span - 0.95) < 1e-12 else max(0.0, 1.0 - span)     # 0.05 literal = v1 bit for bit
    O, _ = D1._coverage(quads, M, draw_order=np.argsort(scores, kind="stable"))
    for j in range(nq):
        col = O[:, j]
        tot = col.sum()
        if tot <= 0:
            continue
        c = int(np.argmax(col))
        if tot - col[c] > spill * tot:                         # quad spans several components
            continue
        if col[c] < p["snap_cov"] * M.area[c]:                 # component not (mostly) covered by this quad
            continue
        if O[c].sum() - col[c] > p["snap_other"] * M.area[c]:  # another kept quad sits on the component
            continue
        x, y, w, h = (int(v) for v in M.bbox[c])
        lim = np.zeros((h, w), dtype=np.uint8)
        D1._fill(lim, D1._offset(quads[j], p["snap_dil"]), 1, x, y)
        region = M.crop(c) & (lim > 0)
        if region.sum() < 4:
            continue
        q = C.quad_from_mask(region)
        if q is None:
            continue
        q = C.order_quad(q + (x, y))
        if C.poly_iou(q, quads[j]) < p["snap_min_iou"]:
            continue
        out[j], snapped[j] = q, True
    return out, snapped


# ----------------------------------------------------------------------------- main entry
def _fl(x):
    """python float or None (non-finite)."""
    x = float(x)
    return x if math.isfinite(x) else None


def _mutex_drop(P: np.ndarray, A: np.ndarray, t_excl: float) -> np.ndarray:
    """bool over the panel quads P: overlaps an anomaly quad of A (IoU > t_excl or > 60 % contained)."""
    inter = shapely.area(shapely.intersection(D1._polys(P)[:, None], D1._polys(A)[None, :]))
    pa, aa = D1._quad_area(P), D1._quad_area(A)
    iou = inter / np.maximum(pa[:, None] + aa[None, :] - inter, 1e-9)
    cont = inter / np.maximum(pa[:, None], 1e-9)
    return ((iou > t_excl) | (cont > 0.6)).any(axis=1)


def decide(image_candidates_df, mask, params: dict, domain: str, return_meta: bool = False):
    """One (key, view): candidates (+ Stage-3/4 columns) -> submission objects. See the module docstring.
    `mask`: bool HxW array, a MaskInfo, or None (mask steps skipped)."""
    if domain not in V.DOMAINS:
        raise ValueError(f"domain must be one of {V.DOMAINS}, got {domain!r}")
    mod = V.mod_of(domain)
    Cd = (image_candidates_df if isinstance(image_candidates_df, Cands2)
          else prepare_candidates(image_candidates_df, domain))
    M = D1.as_mask_info(mask)
    p = resolve_params(params, domain)
    anom_label = C.ANOM[mod]
    W, H = C.IMG_WH[mod]
    if M is not None:
        H, W = M.shape
    geom_src = p["geom_src"]
    if len(Cd) and not Cd.has_geom.get(geom_src, False):
        raise ValueError(f"decide: geom_src {geom_src!r} needs column {GEOM_COLS[geom_src]!r}, which the candidate "
                         f"table of this image does not have (domain {domain})")
    all_quads = Cd.geom[geom_src] if len(Cd) else Cd.quads

    # a) scores
    s_panel, s_anom, n_det, gate_fire = compute_scores(Cd, p)
    s_mod = np.maximum(s_panel, s_anom)

    # b) keep
    keep = np.ones(len(Cd), dtype=bool)
    if p["keep"]:
        keep &= s_mod >= p["t_keep"]
    if p["mask_filter"]:
        keep &= Cd.feat["mask_frac"] >= p["t_mask"]
    idx = np.flatnonzero(keep)
    idx = idx[np.lexsort((Cd.cand_id[idx], -s_mod[idx]))]            # score desc, ties by cand_id
    quads = all_quads[idx].copy()

    # c) duplicate suppression
    if len(idx) > 1 and (p["nms"] or p["union_cover"]):
        sel = D1._nms(quads, D1._quad_area(quads), p)
        idx, quads = idx[sel], quads[sel]

    kind = ["det"] * len(idx)
    # d) mask snapping
    if p["snap"] and M is not None and len(idx):
        quads, snapped = _snap(quads, s_mod[idx], M, p)
        kind = ["snap" if s else "det" for s in snapped]

    # g) labels: threshold OR anti-veto gate (+ g' rescue, + mutual exclusion)
    gate_k = gate_fire[idx]
    is_anom = (s_anom[idx] >= p["t_anom"]) | gate_k
    rescued = np.zeros(len(idx), dtype=bool)
    v3s = v3rk = None
    if mod == "IR" and len(idx):
        r_m, v3s, v3rk = rescue_mask(Cd, idx, is_anom, p)
        if p["rescue"]:
            rescued = r_m
            is_anom = is_anom | rescued
    deg = s_mod[idx] if p["degrade"] == "module" else s_panel[idx]
    is_panel = (~is_anom) & (deg >= p["t_panel"])
    if p["mutex"] and is_anom.any() and is_panel.any():
        pi = np.flatnonzero(is_panel)
        is_panel[pi[_mutex_drop(quads[pi], quads[is_anom], p["t_excl"])]] = False
    elif not p["mutex"]:
        is_panel = deg >= p["t_panel"]                       # anomalies are emitted twice (ablation)

    # e) recovery (against every quad that will be emitted)
    rec = []
    if p["recover"] and M is not None:
        rec = D1._recover(quads[is_anom | is_panel], M, p)
        if rec and p["mutex"] and is_anom.any():             # recovered panels obey the anomaly mutex too
            drop = _mutex_drop(np.stack(rec), quads[is_anom], p["t_excl"])
            rec = [r for r, d in zip(rec, drop) if not d]

    # f) dilation + h) reasons + output
    objs, meta = [], []
    clip, nd = bool(p["clip_to_image"]), int(p["round"])

    def _emit(q, label, score, extra, reason=None):
        off = (p["off_mask_px"] if extra["kind"] in ("snap", "rec") else p["off_px"])
        if p["dilate"]:
            q = D1._offset(q, off + p["off_rel"] * math.sqrt(max(C.poly_area(q), 0.0)))
        q = D1.finalize_quad(q, W, H, clip)
        if q is None:
            return
        o = {"label": label, "points": D1._round_pts(q, nd)}
        if reason is not None:
            o["reason"] = reason
        objs.append(o)
        meta.append({"score": float(score), **extra})

    ir = mod == "IR"
    for t, i in enumerate(idx):
        base = {"cand_id": int(Cd.cand_id[i]), "kind": kind[t], "s_panel": float(s_panel[i]),
                "s_anom": float(s_anom[i]), "geom_src": geom_src}
        if ir:
            base.update(s_fuse=float(s_anom[i]), n_det=int(n_det[i]), gate_fire=bool(gate_k[t]),
                        u3=_fl(Cd.sig["u3"][i]), v3_zmax=_fl(Cd.sig["v3_zmax"][i]),
                        v3_d95_n=_fl(Cd.sig["v3_d95_n"][i]))
        if is_anom[t]:
            reason, src, probs = D1.choose_reason(int(i), Cd, anom_label, p)
            if src == "stage4" and Cd.rsn_src and Cd.rsn_src[i]:
                src = Cd.rsn_src[i]                          # v1 | vlm+clf+xm | clf+xm (reason_mbr.reason_src)
            ex = {**base, "reason_src": src, "cause_probs": probs, "rescued": bool(rescued[t]),
                  "vlm_src": (Cd.vlm_src[i] if Cd.vlm_src and Cd.vlm_src[i] else "none"),
                  "xm_e": Cd.xm_e[i] if Cd.xm_e else None}
            if v3s is not None:
                ex.update(v2_r=_fl(v3s[t]), v2_rank=int(v3rk[t]))
            score = s_anom[i]
            if gate_k[t]:
                score = max(score, float(p["t_anom"]))
            _emit(quads[t], anom_label, 10.0 + score, ex, reason)
        if is_panel[t]:
            _emit(quads[t], "solar_panel", s_mod[i], base)
    for q in rec:
        _emit(q, "solar_panel", -1.0, {"cand_id": -1, "kind": "rec", "s_panel": 0.0, "s_anom": 0.0,
                                       "geom_src": geom_src})

    # cap (anomalies first, then by score) and stable output order
    order = sorted(range(len(objs)), key=lambda k: -meta[k]["score"])[: int(p["max_objects"])]
    objs, meta = [objs[k] for k in order], [meta[k] for k in order]
    return (objs, meta) if return_meta else objs
