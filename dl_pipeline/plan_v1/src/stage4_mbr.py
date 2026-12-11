# -*- coding: utf-8 -*-
"""Stage 4 / step 4 (PLAN.md strategy 5.3-5.4): fuse classifier + VLM cause probabilities and pick the reason
sentence by minimum-Bayes-risk over the BERTScore bank.

    python src/stage4_mbr.py                 # fuse -> choose scoring -> MBR -> reason_mbr tables + report
    python src/stage4_mbr.py --steps study   # bank-only scoring study (simulated classifiers; no upstream needed)

Fusion (per modality, on OOF GT rows):  p = softmax(a * log p_clf + b * log p_vlm + g * log prior)
  a, b >= 0 (their sum is the inverse temperature), g = prior correction for the class-balanced training of both
  models (mbr.fuse_prior). Fitted by maximum likelihood on OOF GT rows.  Rows WITHOUT a VLM output (candidates below
  the VLM's infer_min_p budget threshold) use a separately fitted classifier-only calibration
  p = softmax(a_clf * log p_clf + g_clf * log prior) (fit_fusion(use_vlm=False) on the same GT rows), never the a / g
  of the joint fit (those were fitted together with b * log p_vlm and would give a re-scaled, prior-shifted
  distribution that was never calibrated).
  OOF rows (GT and candidate rows) of fold k get the fusion fitted on the OTHER folds' OOF GT rows (cross-fitted:
  Stage 5 scores OOF F1_TEXT / picks reason_mode from these rows, so they must not be in-sample); the parameters
  fitted on all OOF GT rows are used for test (checkpoints/vlm_reason/mbr_params.json).  lam / beta / cause weights
  are then chosen on the cross-fitted OOF GT rows.
Scoring choice ("item 0"): the hidden references are unknown, so every decision rule is evaluated under three
  truths of the per-sentence score s:  S (refs == train sentences of the cause), sub (refs == a random half of
  them, averaged over draws) and S_loo (the emitted sentence's nearest reference is absent). MBR decides with
  M_lam = lam*S + (1-lam)*S_loo and optional cause_weights w_c = (mean_k m_k / m_c)^beta (gradient of the
  harmonic mean, iterated on OOF: protects rare / weak causes). (lam, beta) = argmax over the grid of the mean
  F1_TEXT across the three truths (ties: worst-truth raw, then mean raw)  [mbr.criterion]; mbr.blend may pin lam.
Evaluation assumes perfect localisation (every anomaly GT matched with its own reason), F1_TEXT computed with
  fastscore.f1_text + reasonbank.make_sent_score (cross-checked against the vectorised evaluator), and compared
  with: medoid of the prior-argmax cause, best constant sentence (per truth), the official baseline's rule
  (paired-modality anomaly -> most frequent sentence of its keyword group), MBR(prior), MBR(clf), MBR(VLM),
  MBR(fused) and the oracle (true cause -> best sentence).
Outputs: oof/reason_mbr.parquet, test_preds/reason_mbr.parquet (SCHEMAS.md), diagnostics/stage4_report.json['mbr'],
         checkpoints/vlm_reason/mbr_params.json (fusion params, lam, beta, cause_weights).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import fastscore  # noqa: E402
import reasonbank as rb  # noqa: E402
import stage4_clf as SC  # noqa: E402
import stage4_common as S  # noqa: E402

TRUTHS = ("S", "sub", "S_loo")
OUT_COLS = ["key", "split", "mod", "stem", "source", "cand_id", "gt_idx", "label", "clf_cause_probs",
            "vlm_cause_probs", "cause_probs", "reason", "exp_score", "argmax_cause"]
EPS = 1e-4


# ============================================================================= bank evaluator
class Evaluator:
    """Vectorised MBR decisions + F1_TEXT under several hypotheses about the hidden references."""

    def __init__(self, pool: str = "all", sub_frac: float = 0.5, sub_draws: int = 20, seed: int = 2026):
        b = rb.load_bank()
        self.b, self.pool = b, pool
        self.cids_all = list(b["cluster_ids"])
        self.rows = {lab: [i for i, (l, k) in enumerate(zip(b["cand_label"], b["cand_kind"]))
                           if l == lab and (pool == "all" or k == pool)] for lab in rb.ANOMALY_LABELS}
        self.cols = {lab: [b["cluster_index"][c] for c in rb.clusters_for(lab)] for lab in rb.ANOMALY_LABELS}
        # truth matrices over (all candidates x all clusters)
        self.truth = {"S": [b["S"]], "S_loo": [b["S_loo"]], "sub": self._sub_draws(sub_frac, sub_draws, seed)}

    def _sub_draws(self, frac, n, seed) -> list:
        b = self.b
        rng = np.random.default_rng(seed)
        sc = np.array(b["sent_cluster"])
        out = []
        for _ in range(int(n)):
            T = np.zeros_like(b["S"])
            for k, c in enumerate(self.cids_all):
                mem = np.flatnonzero(sc == c)
                keep = rng.choice(mem, size=max(1, int(round(frac * len(mem)))), replace=False)
                T[:, k] = b["BS"][:, keep].max(axis=1)
            out.append(T)
        return out

    def M(self, label: str, lam: float) -> np.ndarray:
        b = self.b
        mat = lam * b["S"] + (1.0 - lam) * b["S_loo"]
        return mat[np.ix_(self.rows[label], self.cols[label])]

    def decide(self, P: np.ndarray, label: str, lam: float, w: dict | None = None) -> np.ndarray:
        """Global candidate indices argmax_y sum_c w_c p_c M_lam[y, c]."""
        M = self.M(label, lam)
        cids = rb.clusters_for(label)
        q = P if w is None else P * np.array([w.get(c, 1.0) for c in cids])[None]
        return np.asarray(self.rows[label])[(q @ M.T).argmax(axis=1)]

    def expected(self, P: np.ndarray, label: str, lam: float, idx: np.ndarray) -> np.ndarray:
        b = self.b
        mat = lam * b["S"] + (1.0 - lam) * b["S_loo"]
        return (mat[np.ix_(idx, self.cols[label])] * P).sum(1)

    def means(self, idx: np.ndarray, causes: list, T: np.ndarray) -> dict:
        ci = self.b["cluster_index"]
        out: dict = {}
        for i, c in zip(idx, causes):
            out.setdefault(c, []).append(T[int(i), ci[c]])
        return {c: float(np.mean(v)) for c, v in out.items()}

    def score(self, idx: np.ndarray, causes: list) -> dict:
        """{truth: {raw, F1_TEXT, means, min_cause}} (sub = average over draws)."""
        res = {}
        for t in TRUTHS:
            vals = [_f1_from_means(self.means(idx, causes, T)) for T in self.truth[t]]
            means = {c: float(np.mean([v["means"][c] for v in vals])) for c in vals[0]["means"]}
            res[t] = {"raw": float(np.mean([v["raw"] for v in vals])), "F1_TEXT": float(np.mean([v["F1_TEXT"] for v in vals])),
                      "means": {c: round(m, 4) for c, m in means.items()},
                      "min_cause": min(means, key=means.get) if means else None}
        return res

    def text(self, i: int) -> str:
        return self.b["candidates"][int(i)]


def _f1_from_means(m: dict) -> dict:
    v = np.array(list(m.values()), dtype=np.float64)
    if len(v) == 0 or (v <= 0).any():
        return {"raw": 0.0, "F1_TEXT": 0.0, "means": m}
    raw = float(len(v) / np.sum(1.0 / v))
    return {"raw": raw, "F1_TEXT": float(min(max((raw - 0.30) / 0.40, 0.0), 1.0)), "means": m}


def _summ(sc: dict) -> dict:
    return {t: {"F1_TEXT": round(sc[t]["F1_TEXT"], 4), "raw": round(sc[t]["raw"], 4), "min_cause": sc[t]["min_cause"],
                "means": sc[t]["means"]} for t in TRUTHS if t in sc}


def _crit(sc: dict, how: str) -> tuple:
    """Selection key (larger is better). mean_f1: mean F1_TEXT over the truths; F1_TEXT saturates at raw 0.7, so
    ties are broken by the worst truth's raw (safety margin above the saturation point), then mean raw."""
    f1 = np.mean([sc[t]["F1_TEXT"] for t in TRUTHS])
    raw = np.mean([sc[t]["raw"] for t in TRUTHS])
    mn = min(sc[t]["raw"] for t in TRUTHS)
    if how == "min_raw":
        return (round(float(mn), 6), float(raw))
    return (round(float(f1), 6), round(float(mn), 6), float(raw))


# ============================================================================= decision rules on a row set
def decide_rows(ev: Evaluator, P_by_lab: dict, lam: float, w: dict | None) -> dict:
    return {lab: ev.decide(P, lab, lam, w) for lab, P in P_by_lab.items() if len(P)}


def cause_weights(ev: Evaluator, P_by_lab: dict, causes_by_lab: dict, lam: float, beta: float, iters: int = 3):
    """Fixed point of w_c = (mean_k m_k / m_c)^beta with m measured under the decision's own scoring M_lam."""
    if beta <= 0:
        return None
    w = None
    mat = lam * ev.b["S"] + (1 - lam) * ev.b["S_loo"]
    for _ in range(iters):
        dec = decide_rows(ev, P_by_lab, lam, w)
        idx = np.concatenate([dec[l] for l in dec])
        cs = [c for l in dec for c in causes_by_lab[l]]
        m = ev.means(idx, cs, mat)
        mm = float(np.mean(list(m.values())))
        w = {c: float((mm / max(v, 1e-3)) ** beta) for c, v in m.items()}
    return w


def eval_rule(ev: Evaluator, dec: dict, causes_by_lab: dict) -> dict:
    idx = np.concatenate([dec[l] for l in dec])
    cs = [c for l in dec for c in causes_by_lab[l]]
    return ev.score(idx, cs)


def grid_search(ev: Evaluator, P_by_lab: dict, causes_by_lab: dict, p4: dict) -> tuple:
    lams = p4["lambdas"] if p4["blend"] == "auto" else [float(p4["blend"])]
    table, best = [], None
    for lam in lams:
        for beta in p4["cw_betas"]:
            w = cause_weights(ev, P_by_lab, causes_by_lab, float(lam), float(beta))
            sc = eval_rule(ev, decide_rows(ev, P_by_lab, float(lam), w), causes_by_lab)
            key = _crit(sc, p4["criterion"])
            table.append({"lam": float(lam), "beta": float(beta), "crit": list(key), **{t: {"F1_TEXT": round(sc[t]["F1_TEXT"], 4),
                          "raw": round(sc[t]["raw"], 4), "min_cause": sc[t]["min_cause"]} for t in TRUTHS}})
            # tie-break towards robust (smaller lam) and no re-weighting: strict improvement required
            if best is None or key > best[0]:
                best = (key, float(lam), float(beta), w)
    return best, table


# ============================================================================= baselines
def _approx_group(label, reason):
    """official_baseline/reason/common.py::approx_group (keyword cause groups)."""
    r = reason or ""
    if label == "crack":
        if re.search("衝擊|撞擊|外力|外物", r):
            return "crack/外力撞擊"
        if re.search("導電|電流|電性", r):
            return "crack/破裂影響導電"
        return "crack/表層局部破損"
    if re.search("旁路|電池串|整串", r):
        return "hotspot/旁路二極體或電池串"
    if re.search("模組板|破裂|破損|龜裂|碎裂|裂損", r):
        return "hotspot/模組板破裂"
    if re.search("隱裂|電性|微裂|接觸|內部", r):
        return "hotspot/隱裂或電性異常"
    if re.search("裂紋", r):
        return "hotspot/電池片裂紋"
    return "hotspot/其他"


def official_rule(ev: Evaluator, label: str, paired_anom: np.ndarray) -> np.ndarray:
    """official_baseline/reason/eval_val.py::baseline - paired-modality anomaly -> most frequent train sentence of
    the 'conduction' (crack) / 'board fracture' (hotspot) keyword group, else of 'surface' / 'latent crack'."""
    b = ev.b
    order = [i for i in np.argsort(-b["freq"], kind="stable") if b["labels"][i] == label]   # train sentences
    want = {True: "crack/破裂影響導電" if label == "crack" else "hotspot/模組板破裂",
            False: "crack/表層局部破損" if label == "crack" else "hotspot/隱裂或電性異常"}
    pick = {}
    for flag, grp in want.items():
        s = next(b["sentences"][i] for i in order if _approx_group(label, b["sentences"][i]) == grp)
        pick[flag] = b["cand_index"][s]
    return np.array([pick[bool(x)] for x in paired_anom])


def best_constant(ev: Evaluator, truth: str) -> dict:
    """Per label, the candidate minimising sum_c 1/T[y, c] (max harmonic mean when it is the only sentence)."""
    T = np.mean(ev.truth[truth], axis=0)
    out = {}
    for lab in rb.ANOMALY_LABELS:
        sub = T[np.ix_(ev.rows[lab], ev.cols[lab])]
        inv = np.where(sub > 0, 1.0 / np.where(sub > 0, sub, 1), np.inf).sum(1)
        out[lab] = ev.rows[lab][int(np.argmin(inv))]
    return out


def baselines(ev: Evaluator, gtrows: pd.DataFrame, P: dict, causes: dict, lam: float, w) -> dict:
    labs = [l for l in rb.ANOMALY_LABELS if len(causes.get(l, []))]
    res = {}
    pri = {l: np.array([rb.prior(l)[c] for c in rb.clusters_for(l)]) for l in labs}
    med = {l: rb.load_bank()["cand_index"][rb.medoid(rb.clusters_for(l)[int(np.argmax(pri[l]))])] for l in labs}
    res["prior_argmax_medoid"] = eval_rule(ev, {l: np.full(len(causes[l]), med[l]) for l in labs}, causes)
    for t in ("S", "S_loo"):
        bc = best_constant(ev, t)
        res[f"best_constant[{t}]"] = eval_rule(ev, {l: np.full(len(causes[l]), bc[l]) for l in labs}, causes)
        res[f"best_constant[{t}]"]["sentences"] = {l: ev.text(bc[l]) for l in labs}
    dec = {}
    for l in labs:
        g = gtrows[gtrows["label"] == l]
        dec[l] = official_rule(ev, l, (g["pair_n_anom"].fillna(0).to_numpy() > 0))
    res["official_rule"] = eval_rule(ev, dec, causes)
    res["mbr_prior"] = eval_rule(ev, decide_rows(ev, {l: np.tile(pri[l], (len(causes[l]), 1)) for l in labs}, lam, None), causes)
    for name in ("clf", "vlm", "fused"):
        if P.get(name):
            res[f"mbr_{name}"] = eval_rule(ev, decide_rows(ev, P[name], lam, w if name == "fused" else None), causes)
    onehot = {l: np.eye(len(rb.clusters_for(l)))[[rb.clusters_for(l).index(c) for c in causes[l]]] for l in labs}
    res["oracle_cause"] = eval_rule(ev, decide_rows(ev, onehot, lam, None), causes)   # true cause, same scoring
    return {k: (_summ(v) if all(t in v for t in TRUTHS) else v) | ({"sentences": v["sentences"]} if "sentences" in v else {})
            for k, v in res.items()}


# ============================================================================= fusion
def _logp(P):
    return np.log(np.clip(P, EPS, 1.0))


def fuse(Pc, Pv, prior, a, b, g, a_clf=None, g_clf=None) -> np.ndarray:
    """Rows with a VLM output: a*log p_clf + b*log p_vlm + g*log prior; rows without: a_clf*log p_clf + g_clf*log
    prior (the classifier-only calibration; defaults to a / g for parameter sets without one)."""
    has_v = ~np.isnan(Pv).any(axis=1)
    a_clf = a if a_clf is None else a_clf
    g_clf = g if g_clf is None else g_clf
    lp = np.log(prior)[None]
    Z = np.where(has_v[:, None], a * _logp(Pc) + g * lp, a_clf * _logp(Pc) + g_clf * lp)
    Z[has_v] += b * _logp(Pv[has_v])
    Z -= Z.max(1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(1, keepdims=True)


def fuse_p(Pc, Pv, prior, prm: dict) -> np.ndarray:
    return fuse(Pc, Pv, prior, prm["a"], prm["b"], prm["g"], prm.get("a_clf"), prm.get("g_clf"))


def fit_fusion_full(Pc, Pv, y, prior, use_prior: bool, use_vlm: bool) -> dict:
    """Joint fusion (a, b, g) on the rows with a VLM output + classifier-only calibration (a_clf, g_clf) on all rows
    (applied to rows without a VLM output)."""
    has_v = ~np.isnan(Pv).any(axis=1)
    if use_vlm:
        prm = fit_fusion(Pc[has_v], Pv[has_v], y[has_v], prior, use_prior, True)
        c = fit_fusion(Pc, np.full_like(Pv, np.nan), y, prior, use_prior, use_vlm=False)
        prm.update(a_clf=c["a"], g_clf=c["g"], nll_clf=c.get("nll"))
    else:
        prm = fit_fusion(Pc, Pv, y, prior, use_prior, False)
        prm.update(a_clf=prm["a"], g_clf=prm["g"], nll_clf=prm.get("nll"))
    return prm


def fit_fusion(Pc, Pv, y, prior, use_prior: bool, use_vlm: bool = True) -> dict:
    from scipy.optimize import minimize
    if len(y) < 5:
        return {"a": 1.0, "b": 1.0 if use_vlm else 0.0, "g": 0.0}

    def f(x):
        a, b, g = x[0], (x[1] if use_vlm else 0.0), (x[2] if use_prior else 0.0)
        P = fuse(Pc, Pv, prior, a, b, g)
        return SC.nll(P, y) + 1e-3 * ((a - 1) ** 2 + (b - 1) ** 2 + g ** 2)

    r = minimize(f, x0=np.array([1.0, 1.0, 0.0]), method="L-BFGS-B",
                 bounds=[(0.0, 6.0), (0.0, 6.0) if use_vlm else (0.0, 0.0), (-3.0, 3.0) if use_prior else (0.0, 0.0)])
    a, b, g = (float(v) for v in r.x)
    return {"a": a, "b": b if use_vlm else 0.0, "g": g if use_prior else 0.0, "nll": float(r.fun)}


def matrices(df: pd.DataFrame, label: str):
    cids = rb.clusters_for(label)
    Pc = np.stack([S.pvec(s, cids, EPS) for s in df["clf_cause_probs"]]) if len(df) else np.zeros((0, len(cids)))
    Pv = np.stack([S.pvec(s, cids, EPS) for s in df["vlm_cause_probs"]]) if len(df) else np.zeros((0, len(cids)))
    y = np.array([cids.index(c) if isinstance(c, str) and c in cids else -1 for c in df["cause"]])
    prior = np.array([rb.prior(label)[c] for c in cids])
    return Pc, Pv, y, prior, cids


def fusion_step(oof: pd.DataFrame, p4: dict) -> tuple:
    """Fit fusion per label; returns (params, report, fused prob arrays for every OOF row)."""
    params, rep = {}, {}
    for lab in rb.ANOMALY_LABELS:
        d = oof[oof["label"] == lab]
        if d.empty:
            continue
        Pc, Pv, y, prior, cids = matrices(d, lab)
        gt = (d["source"] == "gt").to_numpy() & (y >= 0)
        has_v = ~np.isnan(Pv).any(axis=1)
        use_vlm = bool(has_v[gt].sum() >= 5)
        fp = bool(p4["fuse_prior"])
        prm = fit_fusion_full(Pc[gt], Pv[gt], y[gt], prior, fp, use_vlm)       # all OOF GT rows -> test
        params[lab] = prm
        # OOF rows (GT + candidates) of fold k: parameters fitted on the other folds' OOF GT rows (cross-fitted)
        Pcv = np.full_like(Pc, np.nan)
        folds = d["fold"].to_numpy()
        by_fold = {}
        for k in np.unique(folds):
            tr = gt & (folds != k)
            te = folds == k
            uv = bool(use_vlm and (tr & has_v).sum() >= 5)
            pk = fit_fusion_full(Pc[tr], Pv[tr], y[tr], prior, fp, uv) if tr.sum() >= 5 else prm
            by_fold[int(k)] = {kk: (round(float(v), 4) if isinstance(v, (int, float)) else v) for kk, v in pk.items()}
            Pcv[te] = fuse_p(Pc[te], Pv[te], prior, pk)
        Pf = fuse_p(Pc, Pv, prior, prm)                     # in-sample (report only)
        r = {"params": prm, "params_cross_fit_by_fold": by_fold, "n_gt": int(gt.sum()),
             "n_gt_with_vlm": int((gt & has_v).sum()), "n_rows_without_vlm": int((~has_v).sum()),
             "clf": SC.cls_metrics(Pc[gt], y[gt], cids)}
        both = gt & has_v
        if both.any():
            Tv = SC.fit_temperature(Pv[both], y[both])
            r["vlm"] = SC.cls_metrics(SC.temper(Pv[both], Tv), y[both], cids) | {"temperature": Tv}
            r["clf_on_vlm_rows"] = SC.cls_metrics(Pc[both], y[both], cids)
        r["fused_insample"] = SC.cls_metrics(Pf[gt], y[gt], cids)
        ok = gt & ~np.isnan(Pcv).any(1)
        r["fused_cv"] = SC.cls_metrics(Pcv[ok], y[ok], cids)
        # classifier-only calibration as used for rows without a VLM output (cross-fitted, all GT rows)
        Pcv_c = np.full_like(Pc, np.nan)
        nov = np.full_like(Pv, np.nan)
        for k in np.unique(folds):
            pk = by_fold[int(k)]
            te = folds == k
            Pcv_c[te] = fuse(Pc[te], nov[te], prior, pk["a"], pk["b"], pk["g"], pk.get("a_clf"), pk.get("g_clf"))
        r["clf_only_calibrated_cv"] = SC.cls_metrics(Pcv_c[gt], y[gt], cids)
        rep[lab] = r
        if np.isnan(Pcv).any():
            raise RuntimeError(f"fusion {lab}: cross-fitted probabilities missing for some OOF rows")
        oof.loc[d.index, "_fused"] = pd.Series(list(Pcv), index=d.index)
        print(f"fusion {lab}: a={prm['a']:.3f} b={prm['b']:.3f} g={prm['g']:+.3f} (clf-only a={prm['a_clf']:.3f} "
              f"g={prm['g_clf']:+.3f}) | acc clf={r['clf'].get('acc', 0):.3f} "
              f"vlm={r.get('vlm', {}).get('acc', float('nan')):.3f} fused(cv)={r['fused_cv'].get('acc', 0):.3f} "
              f"macroF1 clf={r['clf'].get('macro_f1', 0):.3f} fused(cv)={r['fused_cv'].get('macro_f1', 0):.3f}")
    return params, rep


def apply_fusion(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    df = df.copy()
    df["_fused"] = None
    for lab, prm in params.items():
        d = df[df["label"] == lab]
        if d.empty:
            continue
        Pc, Pv, _, prior, _ = matrices(d, lab)
        df.loc[d.index, "_fused"] = pd.Series(list(fuse_p(Pc, Pv, prior, prm)), index=d.index)
    return df


# ============================================================================= io
def load_table(kind: str) -> pd.DataFrame:
    f = C.load_df(S.FEAT[kind])
    c = C.load_df(S.CLF[kind])[S.ID_COLS + ["clf_cause_probs"]]
    df = f.merge(c, on=S.ID_COLS, how="inner")
    if S.VLM[kind].exists():
        v = C.load_df(S.VLM[kind])[S.ID_COLS + ["vlm_cause_probs"]]
        df = df.merge(v, on=S.ID_COLS, how="left")
    else:
        df["vlm_cause_probs"] = None
    df["vlm_cause_probs"] = df["vlm_cause_probs"].where(df["vlm_cause_probs"].notna(), "{}")
    return df.reset_index(drop=True)


def fastscore_check(ev: Evaluator, gtrows: pd.DataFrame, reasons: list, lam: float) -> dict:
    """F1_TEXT of the chosen reasons on the OOF GT rows with the official-metric code path (perfect localisation)."""
    gt_all = rb.gt_with_causes(C.load_gt())
    keys = sorted(set(gtrows["key"]))
    gt = {k: gt_all[k] for k in keys}
    pred: dict = {k: [] for k in keys}
    for (k, gi), r in zip(zip(gtrows["key"], gtrows["gt_idx"]), reasons):
        o = gt_all[k][int(gi)]
        pred[k].append({"label": o["label"], "points": o["points"], "reason": r})
    out = {}
    for name, ss in (("S", rb.make_sent_score()), ("S_loo", rb.make_sent_score(robust=True)),
                     (f"blend{lam:g}", rb.make_sent_score(blend=lam))):
        t = fastscore.f1_text(pred, gt, ss, keys)
        out[name] = {"F1_TEXT": round(t["F1_TEXT"], 4), "raw": round(t["raw"], 4),
                     "means": {c: round(v, 4) for c, v in (t.get("means") or {}).items()}, "why": t.get("why")}
    return out


# ============================================================================= main step
def run_mbr(p4: dict) -> dict:
    ev = Evaluator(p4["pool"], float(p4["sub_frac"]), int(p4["sub_draws"]), S.seed())
    oof = load_table("oof")
    test = load_table("test") if S.FEAT["test"].exists() and S.CLF["test"].exists() else None
    oof["_fused"] = None
    params, frep = fusion_step(oof, p4)
    gtr = oof[(oof["source"] == "gt") & oof["cause"].notna()]
    labs = [l for l in rb.ANOMALY_LABELS if (gtr["label"] == l).any()]
    causes = {l: list(gtr[gtr["label"] == l]["cause"]) for l in labs}
    Pf = {l: np.stack(gtr[gtr["label"] == l]["_fused"].to_numpy()) for l in labs}
    best, table = grid_search(ev, Pf, causes, p4)
    (_, lam, beta, w) = best
    print(f"MBR choice: lam={lam} beta={beta} weights={w}")
    # baselines on the same rows (clf / vlm alone use the same lam; VLM rows without output fall back to clf)
    Pc = {l: matrices(gtr[gtr["label"] == l], l)[0] for l in labs}
    Pv = {}
    for l in labs:
        pv = matrices(gtr[gtr["label"] == l], l)[1]
        Pv[l] = np.where(np.isnan(pv), Pc[l], pv)
    base = baselines(ev, gtr, {"clf": Pc, "vlm": Pv, "fused": Pf}, causes, lam, w)
    # ---- apply to every row
    outs = {}
    for kind, df in (("oof", oof), ("test", test)):
        if df is None:
            continue
        if kind == "test":
            df = apply_fusion(df, params)
        rows = []
        for lab in labs:
            d = df[df["label"] == lab]
            if d.empty:
                continue
            P = np.stack(d["_fused"].to_numpy())
            idx = ev.decide(P, lab, lam, w)
            ex = ev.expected(P, lab, lam, idx)
            cids = rb.clusters_for(lab)
            o = d[S.ID_COLS + ["label", "clf_cause_probs", "vlm_cause_probs"]].copy()
            o["cause_probs"] = [S.pjson(S.vdict(p, cids)) for p in P]
            o["reason"] = [ev.text(i) for i in idx]
            o["exp_score"] = ex
            o["argmax_cause"] = [cids[int(k)] for k in P.argmax(1)]
            o["_cause"] = d["cause"].to_numpy()
            o["_p_anom"] = d["p_anom"].to_numpy()
            rows.append(o)
        outs[kind] = pd.concat(rows, ignore_index=True)
        C.save_df(outs[kind][OUT_COLS], S.MBR[kind])
        print(f"{kind}: {len(outs[kind])} rows -> {S.MBR[kind]}")
    # ---- checks / diagnostics
    o = outs["oof"]
    og = o[(o["source"] == "gt")].merge(gtr[S.ID_COLS], on=S.ID_COLS)
    fs = fastscore_check(ev, og, list(og["reason"]), lam)
    chosen = eval_rule(ev, {l: np.array([rb.load_bank()["cand_index"][r] for r in og[og["label"] == l]["reason"]])
                            for l in labs}, {l: list(og[og["label"] == l]["_cause"]) for l in labs})
    for t in ("S", "S_loo"):
        if abs(chosen[t]["F1_TEXT"] - fs[t]["F1_TEXT"]) > 1e-3:
            raise AssertionError(f"vectorised F1_TEXT[{t}] {chosen[t]['F1_TEXT']} != fastscore {fs[t]['F1_TEXT']}")
    cand_rep = {}
    for kind, df in outs.items():
        c = df[df["source"] == "cand"]
        hi = c[c["_p_anom"] >= float(S.s4()["features"]["anom_thr"])]
        cand_rep[kind] = {"n_rows": int(len(c)), "n_p_anom_gt_thr": int(len(hi)),
                          "argmax_cause_counts_p_gt_thr": {k: int(v) for k, v in hi["argmax_cause"].value_counts().items()},
                          "n_distinct_reasons": int(c["reason"].nunique()),
                          "uncovered_causes_p_gt_thr": [cc for l in labs for cc in rb.clusters_for(l)
                                                        if cc not in set(hi["argmax_cause"])]}
        if kind == "oof":
            m = c[c["_cause"].notna()]
            if len(m):
                cand_rep[kind]["matched_cand_argmax_acc"] = float((m["argmax_cause"] == m["_cause"]).mean())
                cand_rep[kind]["matched_cand_recall_by_cause"] = {
                    k: round(float((g["argmax_cause"] == k).mean()), 4) for k, g in m.groupby("_cause")}
    mp = {"fusion": params, "lam": lam, "beta": beta, "cause_weights": w, "pool": p4["pool"],
          "criterion": p4["criterion"]}
    C.write_json(S.CKPT_DIR / "mbr_params.json", mp)
    rep = {"choice": mp, "fusion": frep, "grid": table, "chosen_vectorised": _summ(chosen), "chosen_fastscore": fs,
           "baselines": base, "candidates": cand_rep,
           "n_oof_gt_rows": int(len(gtr)), "oof_gt_causes": {k: int(v) for k, v in gtr["cause"].value_counts().items()},
           "note": "OOF numbers assume perfect localisation; rare causes crack_2/hotspot_2 are single physical modules "
                   "visible in every fold (fold leak) -> optimistic for them."}
    return rep


# ============================================================================= bank-only study (item 0 numbers)
def simulate(ev: Evaluator, p4: dict, accs=(0.5, 0.6, 0.7, 0.8, 0.9), seed: int = 0) -> dict:
    """Scoring study without upstream models: train GT causes + synthetic calibrated classifiers of a given
    top-1 accuracy (logit margin mu on the true cause + N(0,1) noise, mu bisected to hit the accuracy)."""
    gt = rb.gt_with_causes(C.load_gt())
    causes = {l: [o["cause"] for objs in gt.values() for o in objs if o.get("label") == l and o.get("cause")]
              for l in rb.ANOMALY_LABELS}
    rng = np.random.default_rng(seed)
    out = {}
    for acc in accs:
        P = {}
        for l, cs in causes.items():
            cids = rb.clusters_for(l)
            y = np.array([cids.index(c) for c in cs])
            noise = rng.normal(0, 1, (len(y), len(cids)))
            lo, hi = 0.0, 10.0
            for _ in range(40):
                mu = (lo + hi) / 2
                Z = noise.copy()
                Z[np.arange(len(y)), y] += mu
                a = float((Z.argmax(1) == y).mean())
                lo, hi = (mu, hi) if a < acc else (lo, mu)
            Z = noise.copy()
            Z[np.arange(len(y)), y] += mu
            E = np.exp(Z - Z.max(1, keepdims=True))
            P[l] = E / E.sum(1, keepdims=True)
        best, table = grid_search(ev, P, causes, {**p4, "blend": "auto"})
        out[f"acc{acc}"] = {"best": {"lam": best[1], "beta": best[2], "crit": list(best[0])}, "grid": table}
    # robustness summary across accuracies: mean criterion per (lam, beta)
    agg: dict = {}
    for v in out.values():
        for r in v["grid"]:
            agg.setdefault((r["lam"], r["beta"]), []).append([r[t]["F1_TEXT"] for t in TRUTHS] + [r[t]["raw"] for t in TRUTHS])
    summ = []
    for (lam, beta), vals in agg.items():
        a = np.mean(vals, axis=0)
        summ.append({"lam": lam, "beta": beta, **{f"F1_{t}": round(float(a[i]), 4) for i, t in enumerate(TRUTHS)},
                     **{f"raw_{t}": round(float(a[3 + i]), 4) for i, t in enumerate(TRUTHS)},
                     "mean_F1": round(float(a[:3].mean()), 4)})
    summ.sort(key=lambda r: (-r["mean_F1"], -(r["raw_S"] + r["raw_sub"] + r["raw_S_loo"])))
    return {"by_accuracy": out, "mean_over_accuracies": summ,
            "rule": "decide with lam*S + (1-lam)*S_loo; evaluate under S / sub (random half of refs) / S_loo"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", default="mbr", help="mbr | study | study,mbr")
    args = ap.parse_args()
    p4 = S.s4()["mbr"]
    steps = set(args.steps.split(","))
    if "study" in steps:
        ev = Evaluator(p4["pool"], float(p4["sub_frac"]), int(p4["sub_draws"]), S.seed())
        with C.timed("stage4_mbr.study"):
            st = simulate(ev, p4)
        S.report_update("bank_scoring_study", st)
        for r in st["mean_over_accuracies"][:8]:
            print(r)
    if "mbr" in steps:
        with C.timed("stage4_mbr"):
            rep = run_mbr(p4)
        S.report_update("mbr", rep)
        b = rep["baselines"]
        for k, v in b.items():
            print(f"{k:24s}", {t: (v[t]["F1_TEXT"], v[t]["raw"], v[t]["min_cause"]) for t in TRUTHS if t in v})
        print("chosen (fastscore):", rep["chosen_fastscore"])
        n_all = int(C.cfg().get("n_folds", C.N_FOLDS))
        folds_vlm = sorted(int(f) for f in (C.read_json(S.REPORT).get("vlm", {}).get("merge", {}) or {}).get("folds_with_oof", []))
        if not C.SMOKE and folds_vlm == list(range(n_all)):
            C.mark_done("STAGE_4", {"lam": rep["choice"]["lam"], "beta": rep["choice"]["beta"],
                                    "chosen_F1_TEXT": {t: rep["chosen_vectorised"][t]["F1_TEXT"] for t in TRUTHS}})


if __name__ == "__main__":
    main()
