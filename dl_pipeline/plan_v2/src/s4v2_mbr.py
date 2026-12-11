# -*- coding: utf-8 -*-
"""Stage 4 / step S4_mbr (WP-F, SCHEMAS_V2.md section 8.4): fusion of the classifier and VLM cause probabilities,
cross-modal Bayesian correction and minimum-Bayes-risk sentence selection for IR hotspots.

    python src/s4v2_mbr.py [--force]

Resumable: a no-op (tables, parameters and their mtimes untouched - the Stage-5 search state is keyed on them) while
the S4_clf / S4_vlm_merge runs, the feature builds, the strict folds and the config are unchanged.

    log p(c) ∝ a·log p_clf(c) + b·log p_vlm(c) + g·log π(c) + [e = 1]·w_e1·ℓ1(c) + [e = 0]·w_e0·ℓ0(c)
    ℓ1(c) = clip(log P(e=1 | c), -max_abs_log, 0)      ℓ0(c) = clip(log P(e=0 | c), -max_abs_log, 0)
    P(e=1 | c) = (n[c, e=1] + alpha) / (n[c] + 2·alpha)

e = xm_e (paired EO image has a candidate with EO p_anom >= xmodal.t_e) or xm_e_mod (xmodal.level: module).
n[c, e] counts train hotspot GT objects (view orig) and is cross-fitted: OOF rows of strict fold k use the counts
of the other folds, test rows all of them (checkpoints/vlm_reason_v2/xmodal.json). Rows without a VLM output use the
classifier-only calibration (a_clf, g_clf). (a, b, g, a_clf, g_clf) are fitted by maximum likelihood on the strict
OOF GT rows of view orig, cross-fitted per fold exactly as v1 `fusion_step`; in `vlm.mode: reuse_v1` the OOF VLM
probabilities come from the leaky v1 folds, so b is bounded by vlm.b_max_leaky (`vlm_oof_leaky: true`).
MBR: v1 `reasonbank.mbr_select_batch` with (lam, beta, cause weights) chosen by v1 `stage4_mbr.grid_search` on the
cross-fitted OOF GT rows of view orig.
Outputs
    {oof,test_preds}/reason_mbr.parquet     v1 columns + view, domain, cause_probs_pre, xm_e, xm_e_mod, xm_shift,
                                            pair_eo_crack_p, pool_reason, vlm_src, reason_src, filled, fill_id;
                                            IR rows computed here, EO rows inherited verbatim (reason_src = 'v1')
    checkpoints/vlm_reason_v2/{xmodal.json, mbr_params.json}
    diagnostics/stage4_v2_report.json['mbr']  fusion metrics, image- vs module-level evidence, the count-shortcut
                                            diagnostic, cross-modal shifts
    logs/STAGE_4.DONE                       when the classifier covers the run's folds and the VLM tables exist
`ReasonLookup` (WP-H) and `decide_rows` (S5_fill) are the reusable entry points. CPU only (rule R10: bank lookups).
"""
from __future__ import annotations

import v2common as V  # noqa: I001  (first project import, rule R2)

import argparse
import sys
from collections import namedtuple

import numpy as np
import pandas as pd

import s4v2_common as S  # noqa: E402

import reasonbank as rb  # noqa: E402  (v1)
import stage4_clf as SC  # noqa: E402  (v1: nll, cls_metrics)
import stage4_mbr as SM  # noqa: E402  (v1: fuse, Evaluator, grid_search)

C = V.C
EPS = SM.EPS
V1_COLS = list(SM.OUT_COLS)
OUT_COLS = V1_COLS + ["view", "domain", "cause_probs_pre", "xm_e", "xm_e_mod", "xm_shift", "pair_eo_crack_p",
                      "pool_reason", "vlm_src", "reason_src", "filled", "fill_id"]
JOIN = S.ID_COLS + ["view", "fill_id"]
# measured on v1 OOF with xm_e = EO OOF p_anom >= 0.5: cause -> [n[c, e=1], n[c]]  (section 8.4)
REF_COUNTS_V1 = {"hotspot_0": [199, 199], "hotspot_1": [2, 197], "hotspot_2": [0, 31], "hotspot_3": [17, 17]}
Reason = namedtuple("Reason", ["reason", "reason_src", "vlm_src", "cause_probs", "xm_e"])


# ============================================================================= cross-modal table
def xmodal_from_counts(counts: dict, alpha: float) -> dict:
    """{"counts": {cause: [n_e1, n]}, "P_e1": {cause: (n_e1 + alpha) / (n + 2 alpha)}} for every hotspot cause."""
    out = {"counts": {}, "P_e1": {}}
    for c in S.cids():
        n1, n = (int(x) for x in (counts.get(c) or [0, 0]))
        if n1 > n or n1 < 0:
            raise ValueError(f"xmodal counts of {c}: n_e1 {n1} > n {n}")
        out["counts"][c] = [n1, n]
        out["P_e1"][c] = float((n1 + alpha) / (n + 2.0 * alpha))
    return out


def _counts(rows: pd.DataFrame) -> dict:
    e = rows["xm_e"].to_numpy().astype(bool)
    cause = rows["cause"].to_numpy()
    return {c: [int((e & (cause == c)).sum()), int((cause == c).sum())] for c in S.cids()}


def xmodal_table(gt_rows: pd.DataFrame, alpha: float) -> dict:
    """Cross-fitted evidence table from train hotspot GT objects (one row per object: cause, fold, xm_e).
    -> {"alpha", "counts", "P_e1" (all folds: test rows), "by_fold": {str(k): {"counts", "P_e1"}}} where the entry of
    fold k is computed WITHOUT the objects of fold k (used for the OOF rows of fold k)."""
    miss = [c for c in ("cause", "fold", "xm_e") if c not in gt_rows.columns]
    if miss:
        raise KeyError(f"xmodal_table: gt_rows lacks {miss}")
    g = gt_rows[gt_rows["cause"].isin(S.cids())]
    out = {"alpha": float(alpha), **xmodal_from_counts(_counts(g), alpha), "by_fold": {}}
    for k in sorted(set(int(f) for f in g["fold"])):
        out["by_fold"][str(k)] = xmodal_from_counts(_counts(g[g["fold"] != k]), alpha)
    return out


def xm_logs(tab: dict, max_abs_log: float) -> tuple:
    """(ℓ1, ℓ0) vectors in cids() order from a {"P_e1": {cause: p}} entry."""
    p1 = np.array([float(tab["P_e1"][c]) for c in S.cids()], dtype=np.float64)
    with np.errstate(divide="ignore"):
        L1 = np.clip(np.log(p1), -float(max_abs_log), 0.0)
        L0 = np.clip(np.log(1.0 - p1), -float(max_abs_log), 0.0)
    return L1, L0


# ============================================================================= fusion
def fuse_v2(Pc, Pv, prior, e, a, b, g, a_clf, g_clf, L1, L0, w_e1, w_e0, return_pre: bool = False):
    """Fused cause posterior (n, K). Pc: classifier probabilities; Pv: VLM probabilities (NaN rows / None = no VLM
    output -> the classifier-only calibration a_clf, g_clf); prior: (K,); e: bool (n,) paired-EO evidence;
    L1 / L0: (K,) or (n, K) clipped log P(e=1|c) / log P(e=0|c). With e == 0 and w_e0 == 0 the result is exactly v1
    `stage4_mbr.fuse`. return_pre=True -> (posterior, posterior before the cross-modal term)."""
    Pc = np.asarray(Pc, dtype=np.float64)
    Pv = np.full_like(Pc, np.nan) if Pv is None else np.asarray(Pv, dtype=np.float64)
    pre = SM.fuse(Pc, Pv, np.asarray(prior, dtype=np.float64), a, b, g, a_clf, g_clf)
    e = np.asarray(e).astype(bool).reshape(-1)
    if len(e) != len(pre):
        raise ValueError(f"fuse_v2: e has {len(e)} entries for {len(pre)} rows")
    T = np.zeros_like(pre)
    if float(w_e1) != 0.0 and e.any():
        T[e] += float(w_e1) * np.broadcast_to(np.asarray(L1, np.float64), pre.shape)[e]
    if float(w_e0) != 0.0 and (~e).any():
        T[~e] += float(w_e0) * np.broadcast_to(np.asarray(L0, np.float64), pre.shape)[~e]
    post = pre
    hit = T.any(axis=1)                                     # rows without a cross-modal term stay bit-identical to v1
    if hit.any():
        Z = np.log(np.clip(pre[hit], 1e-300, 1.0)) + T[hit]
        Z -= Z.max(axis=1, keepdims=True)
        E = np.exp(Z)
        post = pre.copy()
        post[hit] = E / E.sum(axis=1, keepdims=True)
    return (post, pre) if return_pre else post


def fit_fusion(Pc, Pv, y, prior, use_prior: bool, b_max: float | None) -> dict:
    """v1 `fit_fusion_full` (joint a, b, g on the rows with a VLM output + classifier-only a_clf, g_clf on all rows)
    with the VLM exponent bounded by b_max (None = the v1 bound 6)."""
    from scipy.optimize import minimize
    has_v = ~np.isnan(Pv).any(axis=1)
    use_vlm = bool(has_v.sum() >= 5)

    def fit(pc, pv, yy, vlm: bool, bmax: float) -> dict:
        if len(yy) < 5:
            return {"a": 1.0, "b": min(1.0, bmax) if vlm else 0.0, "g": 0.0, "nll": None}

        def f(x):
            aa, bb, gg = x[0], (x[1] if vlm else 0.0), (x[2] if use_prior else 0.0)
            return SC.nll(SM.fuse(pc, pv, prior, aa, bb, gg), yy) + 1e-3 * ((aa - 1) ** 2 + (bb - 1) ** 2 + gg ** 2)

        r = minimize(f, x0=np.array([1.0, min(1.0, bmax) if vlm else 0.0, 0.0]), method="L-BFGS-B",
                     bounds=[(0.0, 6.0), (0.0, bmax) if vlm else (0.0, 0.0), (-3.0, 3.0) if use_prior else (0.0, 0.0)])
        aa, bb, gg = (float(v) for v in r.x)
        return {"a": aa, "b": bb if vlm else 0.0, "g": gg if use_prior else 0.0, "nll": float(r.fun)}

    cap = 6.0 if b_max is None else float(b_max)
    nov = np.full_like(Pv, np.nan)
    c = fit(Pc, nov, y, False, 6.0)
    if use_vlm:
        prm = fit(Pc[has_v], Pv[has_v], y[has_v], True, cap)
        free = fit(Pc[has_v], Pv[has_v], y[has_v], True, 6.0) if cap < 6.0 else prm
        prm["b_unbounded"] = free["b"]
    else:
        prm = dict(c)
        prm["b_unbounded"] = 0.0
    prm.update(a_clf=c["a"], g_clf=c["g"], nll_clf=c["nll"], n=int(len(y)), n_with_vlm=int(has_v.sum()))
    return prm


def _matrices(df: pd.DataFrame) -> tuple:
    ids = S.cids()
    Pc = S.pmat(df["clf_cause_probs"], EPS)
    if len(df) and np.isnan(Pc).any():
        raise ValueError("reason fusion: rows without classifier probabilities (stage4_clf_probs is incomplete)")
    Pv = S.pmat(df["vlm_cause_probs"], EPS)
    y = np.array([ids.index(c) if isinstance(c, str) and c in ids else -1 for c in df["cause"]], dtype=np.int64)
    return Pc, Pv, y


def _evidence(df: pd.DataFrame, level: str) -> np.ndarray:
    if level not in ("image", "module"):
        raise ValueError(f"stage4.xmodal.level must be image | module, got {level!r}")
    return df["xm_e" if level == "image" else "xm_e_mod"].to_numpy().astype(bool)


def fuse_frame(df: pd.DataFrame, prm: dict, tab: dict, xm: dict, level: str | None = None) -> tuple:
    """(posterior, pre-cross-modal posterior) of the rows of `df` under one parameter set and one evidence table."""
    Pc, Pv, _ = _matrices(df)
    L1, L0 = xm_logs(tab, float(xm["max_abs_log"]))
    e = _evidence(df, level or str(xm["level"]))
    return fuse_v2(Pc, Pv, S.prior_vec(), e, prm["a"], prm["b"], prm["g"], prm.get("a_clf"), prm.get("g_clf"), L1, L0,
                   float(xm["w_e1"]), float(xm["w_e0"]), return_pre=True)


def select(P: np.ndarray, mp: dict) -> tuple:
    """(sentences, expected scores) of v1 mbr_select_batch under the stored lam / cause weights."""
    if len(P) == 0:
        return [], np.zeros(0)
    return rb.mbr_select_batch(P, S.LABEL, pool=mp["pool"], blend=float(mp["lam"]), cause_weights=mp.get("cause_weights"))


def decide_frame(df: pd.DataFrame, post: np.ndarray, pre: np.ndarray, mp: dict) -> pd.DataFrame:
    """reason_mbr rows (OUT_COLS) of feature rows `df` (with clf / vlm probabilities and vlm_src) and their fused
    posteriors."""
    ids = S.cids()
    sent, exp = select(post, mp)
    o = S.with_fill_cols(df)[S.ID_COLS + ["label", "clf_cause_probs", "vlm_cause_probs", "view", "domain", "xm_e",
                                          "xm_e_mod", "pair_eo_crack_p", "pool_reason", "vlm_src", "filled",
                                          "fill_id"]].copy()
    o["cause_probs"] = S.pjson_rows(post)
    o["cause_probs_pre"] = S.pjson_rows(pre)
    o["xm_shift"] = 0.5 * np.abs(post - pre).sum(axis=1) if len(o) else np.zeros(0)
    o["reason"] = list(sent)
    o["exp_score"] = np.asarray(exp, dtype=np.float64)
    o["argmax_cause"] = [ids[int(k)] for k in post.argmax(axis=1)] if len(o) else []
    has_v = o["vlm_src"].isin(list(S.VLM_REAL) + ["v1_oof_leaky"]).to_numpy() if len(o) else np.zeros(0, bool)
    o["reason_src"] = np.where(has_v, "vlm+clf+xm", "clf+xm")
    o["xm_e"] = o["xm_e"].astype(bool)
    o["xm_e_mod"] = o["xm_e_mod"].astype(bool)
    return o[OUT_COLS]


# ============================================================================= tables
def load_table(kind: str) -> pd.DataFrame:
    """stage4_features ⟕ clf (inner) ⟕ vlm (left) on the row identity; vlm_cause_probs '{}' / vlm_src 'none' when
    a row has no VLM output."""
    f = S.with_fill_cols(V.load_df(S.FEAT[kind]))
    c = S.with_fill_cols(V.load_df(S.CLF[kind]))[JOIN + ["clf_cause_probs"]]
    df = f.merge(c, on=JOIN, how="inner")
    if len(df) != len(f):
        print(f"[s4v2_mbr] WARN {kind}: {len(f) - len(df)} of {len(f)} feature rows have no classifier row "
              f"(strict folds without a model) and get no reason_mbr row", flush=True)
    if S.VLM[kind].exists():
        v = S.with_fill_cols(V.load_df(S.VLM[kind]))[JOIN + ["vlm_cause_probs", "vlm_src"]]
        dup = int(v.duplicated(JOIN).sum())
        if dup:
            raise ValueError(f"{S.VLM[kind]}: {dup} duplicated rows on {JOIN}")
        df = df.merge(v, on=JOIN, how="left")
    else:
        df["vlm_cause_probs"], df["vlm_src"] = None, None
    none = df["vlm_cause_probs"].isna() | (df["vlm_cause_probs"] == "") | (df["vlm_cause_probs"] == "{}")
    df["vlm_cause_probs"] = df["vlm_cause_probs"].where(~none, "{}")
    df["vlm_src"] = df["vlm_src"].where(~none & df["vlm_src"].notna(), "none")
    bad = sorted(set(df["vlm_src"]) - set(S.VLM_SRCS))
    if bad:
        raise ValueError(f"{S.VLM[kind]}: unknown vlm_src values {bad}")
    return df.reset_index(drop=True)


def inherited_eo(kind: str) -> pd.DataFrame:
    """EO rows of the v1 reason_mbr table, verbatim, with the v2 columns (reason_src = 'v1')."""
    d = V.load_df(V.inh(f"v1_stage4/{kind}_reason_mbr.parquet"))
    d = d[d["mod"] == "EO"][V1_COLS].copy()
    d["view"], d["domain"] = "orig", "EO"
    d["cause_probs_pre"] = d["cause_probs"]
    d["xm_e"], d["xm_e_mod"], d["xm_shift"], d["pair_eo_crack_p"] = False, False, 0.0, np.nan
    d["pool_reason"], d["vlm_src"], d["reason_src"], d["filled"], d["fill_id"] = "", "v1", "v1", False, -1
    d["fill_id"] = d["fill_id"].astype(np.int64)
    return d[OUT_COLS].reset_index(drop=True)


def load_params() -> tuple:
    """(mbr_params.json, xmodal.json) - the test-row parameters used by S5_fill."""
    for p in (S.MBR_PARAMS, S.XMODAL_JSON):
        if not p.exists():
            raise FileNotFoundError(f"{p} missing - produced by step S4_mbr (python src/s4v2_mbr.py)")
    return V.read_json(S.MBR_PARAMS), V.read_json(S.XMODAL_JSON)


def decide_rows(df: pd.DataFrame) -> pd.DataFrame:
    """reason_mbr rows of TEST-like rows (features + clf_cause_probs + vlm_cause_probs + vlm_src) with the stored
    all-fold fusion parameters, evidence table and MBR choice (S5_fill)."""
    mp, xt = load_params()
    xm = dict(mp["xmodal"])
    df = df.reset_index(drop=True)
    post, pre = fuse_frame(df, mp["fusion"][S.LABEL], xt, xm) if len(df) else (np.zeros((0, len(S.cids()))),) * 2
    return decide_frame(df, post, pre, mp)


# ============================================================================= lookup for Stage 5 (WP-H)
class ReasonLookup:
    """Dict-like view of a reason_mbr table for the submission writer:
        (key, view, cand_id) -> Reason(reason, reason_src, vlm_src, cause_probs: dict, xm_e: bool)   candidate rows
        (key, fill_id)       -> Reason(...)                                            filled polygons (fill_id >= 0)
    `find(key, view, cand_id, poly)` resolves an emitted object: by candidate id when cand_id >= 0, else by the
    filled polygon of the same key (exact JSON, then IoU >= min_iou). GT rows are not exposed."""

    def __init__(self, df: pd.DataFrame | None = None, kind: str = "test"):
        if df is None:
            df = V.load_df(S.MBR[kind])
        df = S.with_fill_cols(df)
        df = df[df["source"] == "cand"]
        self._d: dict = {}
        self._poly: dict = {}
        xm = df["xm_e"].fillna(False).astype(bool) if "xm_e" in df.columns else pd.Series(False, index=df.index)
        for key, view, cid, fid, reason, rs, vs, cp, e in zip(
                df["key"], df["view"], df["cand_id"], df["fill_id"], df["reason"], df["reason_src"], df["vlm_src"],
                df["cause_probs"], xm):
            r = Reason(reason, rs, vs, S.pload(cp), bool(e))
            if int(fid) >= 0:
                self._d[(key, int(fid))] = r
            if int(cid) >= 0:
                self._d[(key, view, int(cid))] = r
        self.n_filled = int((df["fill_id"] >= 0).sum())

    def attach_polys(self, feat: pd.DataFrame | None = None, kind: str = "test") -> "ReasonLookup":
        """Index the polygons of the filled rows (from stage4_features) so that `find` can match by geometry."""
        if feat is None:
            feat = V.load_df(S.FEAT[kind])
        feat = S.with_fill_cols(feat)
        self._poly = {}
        for key, fid, poly in zip(feat["key"], feat["fill_id"], feat["poly"]):
            if int(fid) >= 0:
                self._poly.setdefault(key, []).append((int(fid), poly, C.poly_from_json(poly)))
        return self

    def find(self, key: str, view: str = "orig", cand_id: int = -1, poly=None, min_iou: float = 0.98):
        """-> (lookup key, Reason) or (None, None)."""
        if int(cand_id) >= 0:
            k = (key, view, int(cand_id))
            return (k, self._d[k]) if k in self._d else (None, None)
        if poly is None:
            return None, None
        if not self._poly and self.n_filled:
            self.attach_polys()
        s = poly if isinstance(poly, str) else C.poly_to_json(np.asarray(poly, dtype=np.float64))
        q = C.poly_from_json(s)
        best, bk = 0.0, None
        for fid, ps, pq in self._poly.get(key, []):
            if ps == s:
                best, bk = 1.0, (key, fid)
                break
            v = C.poly_iou(q, pq)
            if v > best:
                best, bk = v, (key, fid)
        if bk is not None and best >= min_iou and bk in self._d:
            return bk, self._d[bk]
        return None, None

    def get(self, k, default=None):
        return self._d.get(k, default)

    def __getitem__(self, k):
        return self._d[k]

    def __contains__(self, k) -> bool:
        return k in self._d

    def __len__(self) -> int:
        return len(self._d)

    def keys(self):
        return self._d.keys()

    def items(self):
        return self._d.items()


# ============================================================================= main step
def _acc(P: np.ndarray, y: np.ndarray, m: np.ndarray) -> dict:
    return SC.cls_metrics(P[m], y[m], S.cids()) if m.any() else {"n": 0}


def _h1_share(P: np.ndarray, m: np.ndarray):
    ids = S.cids()
    if "hotspot_1" not in ids or not m.any():
        return None
    return float((P[m].argmax(axis=1) == ids.index("hotspot_1")).mean())


def run() -> dict:
    import stage5_decide as D5                               # v1: cluster_of_sentence (bank lookup, allow_live=False)
    mb, xm, vcfg = S.p4("mbr"), S.p4("xmodal"), S.p4("vlm")
    ids = S.cids()
    prior = S.prior_vec()
    leaky = vcfg["mode"] == "reuse_v1"
    b_max = float(vcfg["b_max_leaky"]) if leaky else None
    oof = load_table("oof")
    test = load_table("test")
    Pc, Pv, y = _matrices(oof)
    folds = oof["fold"].to_numpy()
    gt = ((oof["source"] == "gt") & (oof["view"] == "orig")).to_numpy() & (y >= 0)
    if not gt.any():
        raise RuntimeError("s4v2_mbr: no OOF hotspot GT row of view orig with a cause - nothing to fit on")
    # ---- cross-modal tables (image level and module level; cross-fitted)
    tabs = {}
    for lv, col in (("image", "xm_e"), ("module", "xm_e_mod")):
        g = oof.loc[gt, ["cause", "fold", col]].rename(columns={col: "xm_e"})
        tabs[lv] = xmodal_table(g, float(xm["alpha"]))
    level = str(xm["level"])
    # ---- fusion parameters: all OOF GT rows (test) + cross-fitted per strict fold (OOF rows)
    use_prior = bool(mb["fuse_prior"])
    fus = {"all": fit_fusion(Pc[gt], Pv[gt], y[gt], prior, use_prior, b_max), "by_fold": {}}
    for k in sorted(set(int(f) for f in folds)):
        tr = gt & (folds != k)
        fus["by_fold"][str(k)] = fit_fusion(Pc[tr], Pv[tr], y[tr], prior, use_prior, b_max) if tr.sum() >= 5 \
            else dict(fus["all"], fallback_all=True)

    def oof_fused(lv: str) -> tuple:
        post, pre = np.full_like(Pc, np.nan), np.full_like(Pc, np.nan)
        for k in sorted(set(int(f) for f in folds)):
            m = folds == k
            tab = tabs[lv]["by_fold"].get(str(k), tabs[lv])
            post[m], pre[m] = fuse_frame(oof[m], fus["by_fold"][str(k)], tab, xm, lv)
        if np.isnan(post).any():
            raise RuntimeError("s4v2_mbr: cross-fitted probabilities missing for some OOF rows")
        return post, pre

    post_o, pre_o = oof_fused(level)
    other = "module" if level == "image" else "image"
    post_alt, _ = oof_fused(other)
    # ---- MBR choice on the cross-fitted OOF GT rows (view orig)
    ev = SM.Evaluator(mb["pool"], float(mb["sub_frac"]), int(mb["sub_draws"]), S.seed())
    causes = {S.LABEL: [ids[int(k)] for k in y[gt]]}
    with V.timed("s4v2_mbr.grid"):
        (crit, lam, beta, w), grid = SM.grid_search(ev, {S.LABEL: post_o[gt]}, causes, mb)
    mp = {"fusion": {S.LABEL: fus["all"]}, "fusion_cross_fit_by_fold": fus["by_fold"], "lam": float(lam),
          "beta": float(beta), "cause_weights": w, "pool": mb["pool"], "criterion": mb["criterion"],
          "xmodal": {k: xm[k] for k in ("level", "match_tol", "t_e", "alpha", "w_e1", "w_e0", "max_abs_log")},
          "vlm_mode": vcfg["mode"], "vlm_oof_leaky": bool(leaky), "b_max_leaky": b_max}
    V.write_json(S.XMODAL_JSON, S.jclean({**tabs[level], "level": level, "t_e": float(xm["t_e"]),
                                           "levels": tabs, "reference_v1_oof": REF_COUNTS_V1}))
    V.write_json(S.MBR_PARAMS, S.jclean(mp))
    # ---- reason tables
    out_o = decide_frame(oof, post_o, pre_o, mp)
    post_t, pre_t = fuse_frame(test, fus["all"], tabs[level], xm) if len(test) else (np.zeros((0, len(ids))),) * 2
    out_t = decide_frame(test, post_t, pre_t, mp)
    eo = {k: inherited_eo(k) for k in ("oof", "test")}
    for kind, o in (("oof", out_o), ("test", out_t)):
        full = pd.concat([o, eo[kind]], ignore_index=True)
        if full["reason"].isna().any() or (full["reason"].astype(str).str.strip() == "").any():
            raise RuntimeError(f"s4v2_mbr: empty reason in {kind} reason_mbr")
        V.save_df(full, S.MBR[kind])
        print(f"[s4v2_mbr] {kind}: {len(o)} IR rows (vlm_src {o['vlm_src'].value_counts().to_dict()}) + "
              f"{len(eo[kind])} inherited EO rows -> {S.MBR[kind]}", flush=True)
    # ---- report
    has_v = ~np.isnan(Pv).any(axis=1)
    agc = ((oof["source"] == "gt") & (oof["view"] == "agc")).to_numpy() & (y >= 0)
    sc = SM.eval_rule(ev, {S.LABEL: np.array([rb.load_bank()["cand_index"][r] for r in out_o.loc[gt, "reason"]])}, causes)
    rep = {"choice": mp, "grid": grid, "crit": list(crit),
           "oof_gt_orig": {"n": int(gt.sum()), "n_with_vlm": int((gt & has_v).sum()),
                           "clf": _acc(Pc, y, gt), "vlm": _acc(np.where(np.isnan(Pv), 1.0 / len(ids), Pv), y, gt & has_v),
                           "fused_pre_xm": _acc(pre_o, y, gt), f"fused_{level}": _acc(post_o, y, gt),
                           f"fused_{other}": _acc(post_alt, y, gt)},
           "oof_gt_agc": {"clf": _acc(Pc, y, agc), "fused": _acc(post_o, y, agc)},
           "chosen_F1_TEXT": SM._summ(sc),
           "xmodal": {"level": level, "tables": tabs, "reference_v1_oof": REF_COUNTS_V1}}
    e_o = _evidence(oof, level)
    h1 = ids.index("hotspot_1") if "hotspot_1" in ids else -1
    rep["xmodal"]["oof_gt_orig"] = {"n_e1": int((gt & e_o).sum()),
                                    "argmax_hotspot_1_with_e1_pre": int((gt & e_o & (pre_o.argmax(1) == h1)).sum()),
                                    "argmax_hotspot_1_with_e1_post": int((gt & e_o & (post_o.argmax(1) == h1)).sum()),
                                    "mean_shift_e1": float(out_o.loc[gt & e_o, "xm_shift"].mean()) if (gt & e_o).any() else 0.0}
    if len(test):
        Pct, Pvt, _ = _matrices(test)
        hv = ~np.isnan(Pvt).any(axis=1)
        e_t = _evidence(test, level)
        clus = np.array([D5.cluster_of_sentence(r, S.LABEL, allow_live=False) for r in out_t["reason"]], dtype=object)
        arr = (test["vp_n_mod_text"].fillna(0).to_numpy() >= 28) if "vp_n_mod_text" in test.columns else np.zeros(len(test), bool)
        rep["test"] = {"n_rows": int(len(test)), "vlm_src": {k: int(v) for k, v in out_t["vlm_src"].value_counts().items()},
                       "by_domain": {k: int(v) for k, v in out_t["domain"].value_counts().items()},
                       "argmax_counts": {k: int(v) for k, v in out_t["argmax_cause"].value_counts().items()},
                       "sentence_cluster_counts": {str(k): int(v) for k, v in pd.Series(clus).value_counts(dropna=False).items()},
                       "n_distinct_reasons": int(out_t["reason"].nunique()),
                       "xm": {"n_e1": int(e_t.sum()),
                              "argmax_hotspot_1_with_e1_pre": int((e_t & (pre_t.argmax(1) == h1)).sum()),
                              "argmax_hotspot_1_with_e1_post": int((e_t & (post_t.argmax(1) == h1)).sum()),
                              "sentence_hotspot_1_with_e1": int((e_t & (clus == "hotspot_1")).sum()),
                              "note": "the zero-contradiction guarantee is the sentence constraint of S5_submit (9.7)"},
                       "count_shortcut": {"rule": "test rows with vp_n_mod_text >= 28: share whose argmax is hotspot_1",
                                          "n_rows": int(arr.sum()), "n_rows_with_vlm": int((arr & hv).sum()),
                                          "vlm_alone": _h1_share(np.where(np.isnan(Pvt), 0.0, Pvt), arr & hv),
                                          "clf_alone": _h1_share(Pct, arr), "clf_alone_on_vlm_rows": _h1_share(Pct, arr & hv),
                                          "fused": _h1_share(post_t, arr), "fused_on_vlm_rows": _h1_share(post_t, arr & hv)}}
    S.report_update("mbr", S.jclean(rep))
    f = fus["all"]
    print(f"[s4v2_mbr] fusion a={f['a']:.3f} b={f['b']:.3f} (unbounded {f['b_unbounded']:.3f}, leaky={leaky}) "
          f"g={f['g']:+.3f} | clf-only a={f['a_clf']:.3f} g={f['g_clf']:+.3f} | lam={lam} beta={beta}", flush=True)
    o = rep["oof_gt_orig"]
    print(f"[s4v2_mbr] OOF GT orig acc: clf {o['clf'].get('acc', float('nan')):.3f} pre-xm "
          f"{o['fused_pre_xm'].get('acc', float('nan')):.3f} fused[{level}] {o[f'fused_{level}'].get('acc', float('nan')):.3f} "
          f"fused[{other}] {o[f'fused_{other}'].get('acc', float('nan')):.3f}", flush=True)
    return rep


def stage_complete() -> tuple:
    """(ok, why): STAGE_4.DONE is written only when the classifier covers the run's folds and the VLM tables of the
    run exist (a fold subset / a missing merge must not mark the stage finished)."""
    if not S.CLF_CALIB.exists():
        return False, f"{S.CLF_CALIB} missing"
    cf = sorted(int(k) for k in V.read_json(S.CLF_CALIB)["folds"])
    if cf != sorted(V.run_folds()):
        return False, f"classifier folds {cf} != run folds {sorted(V.run_folds())}"
    for kind in ("oof", "test"):
        if not S.VLM[kind].exists():
            return False, f"{S.VLM[kind]} missing (step S4_vlm_merge)"
    return True, ""


def step_signature() -> dict:
    """Identity of the inputs: the runs of S4_clf and S4_vlm_merge that produced the probability tables, the two
    feature builds, the strict folds and the fusion / cross-modal / MBR config. S5_fill rows (upserted into the test
    tables with the stored parameters) do not enter it."""
    v = S.p4("vlm")
    return {"clf_run": S.run_id("clf"), "merge_run": S.run_id("vlm_merge"),
            "clf_oof": S.stamp(S.CLF["oof"]), "vlm_oof": S.stamp(S.VLM["oof"]),      # never touched by S5_fill
            "test_tables": [S.CLF["test"].exists(), S.VLM["test"].exists()], "feat_oof": S.feature_build("oof"),
            "feat_test": S.feature_build("test"), "folds_file": S.stamp(V.folds_path()), "smoke": bool(V.SMOKE),
            "cfg": S.cfg_hash({"mbr": S.p4("mbr"), "xmodal": S.p4("xmodal"), "seed": S.seed(),
                               "vlm": {k: v.get(k) for k in ("mode", "b_max_leaky")}})}


def step_outputs() -> list:
    return [S.MBR["oof"], S.MBR["test"], S.MBR_PARAMS, S.XMODAL_JSON]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="redo the step even if its inputs are unchanged")
    args = ap.parse_args(argv)
    C.seed_everything(S.seed())
    flag = V.guard_write(V.LOGS / "STAGE_4.DONE")
    sig = step_signature()
    current = (not args.force and None not in (sig["clf_run"], sig["merge_run"], sig["feat_oof"], sig["feat_test"])
               and S.done_current("mbr", sig, step_outputs()) and bool(S.report_section("mbr").get("choice")))
    if current:
        rep = S.report_section("mbr")
        print(f"[s4v2_mbr] {S.MBR['oof'].name} (oof, test) and the parameters are current (S4_clf / S4_vlm_merge "
              f"runs, features and config unchanged; --force redoes the step)", flush=True)
    else:
        if flag.exists():                                    # a re-run must not inherit the flag of older tables:
            flag.unlink()                                    # it is rewritten below only when the stage is complete
            print(f"[s4v2_mbr] removed the stale {flag.name} (rewritten when this run completes the stage)", flush=True)
        S.done_clear("mbr")
        with V.timed("s4v2_mbr"):
            rep = run()
        S.done_write("mbr", sig)
    ok, why = stage_complete()
    if ok and current and flag.exists():
        return 0
    if ok:
        V.mark_done("STAGE_4", {"lam": rep["choice"]["lam"], "beta": rep["choice"]["beta"],
                                "vlm_mode": rep["choice"]["vlm_mode"], "n_test_rows": (rep.get("test") or {}).get("n_rows", 0)})
    else:
        if flag.exists():
            flag.unlink()
        print(f"[s4v2_mbr] STAGE_4.DONE not written: {why}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
