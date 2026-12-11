# -*- coding: utf-8 -*-
"""Stage 4 / step 2 (PLAN.md strategy 5.3): cross-modal cause classifier, 5 folds, per modality.

    python src/stage4_clf.py [--folds 0,1,2,3,4] [--force]

Per modality (EO -> crack causes, IR -> hotspot causes) and fold k:
  features    = stage4_features.feature_columns(mod) minus clf.drop_features: stage-3 outputs, quad geometry, image
                context, paired-modality status (OOF predictions only, incl. the paired v2 maxima), IR thermal_v2
                (末端亮點 v2 + scale-free hot geometry + low_res_flag + v2_score) / EO relative brightness, t_* / e_*.
  train rows  = fold-train GT anomalies (weight 1) + fold-train OOF candidates matched to an anomaly GT with
                IoU >= clf.cand_min_iou (weight clf.cand_weight; realistic detector quads / stage-3 inputs)
                + IR GT round-trip twins (weight clf.rt_twin_weight): the same objects with the v2 columns of the
                test-like ironbow round trip (cache/thermal_v2_train_gt_rt.parquet) so the model does not tie a cause
                to gray-domain v2 levels (200/696 test IR are pseudo-colour: Δ_self x1.56, saturation up);
                class-balanced sample weights (sum of weights equal per cause present in the fold).
  models      = sklearn HistGradientBoostingClassifier and a standardised multinomial LogisticRegression
                (both always fitted; cheap). Which one is used is clf.model:
                  hgb   HGB, falling back to LR for a fold whose rarest cause has < clf.min_class_hgb GT instances
                  lr | blend (normalised geometric mean) | auto (lowest OOF NLL on GT rows among hgb/lr/blend)
  OOF         = fold-k model on fold-k val rows (GT + candidates); test = mean of the fold models.  When the model
                uses the Stage-3 embeddings (emb_*), every test row is predicted once per Stage-3 fold embedding
                (test_preds/crop_cls_emb_folds.parquet) and the probabilities are averaged over (Stage-4 fold model x
                Stage-3 fold embedding): the models are fitted on single-fold OOF embeddings, while the fold-mean test
                embedding of crop_cls_probs is shrunk (~0.8x per-dimension std) -> out of distribution.
  calibration = one temperature per modality.  OOF rows of fold k use the temperature fitted on the OTHER folds' OOF
                GT rows (cross-fitted, so Stage 5 / the MBR fusion never see in-sample calibrated probabilities;
                fallback to the all-fold temperature when the other folds have < 5 GT rows); test uses the
                temperature fitted on all OOF GT rows.
Report (stage4_report.json['clf']['by_mod'][mod]):
  per-cluster recall of the production model on OOF GT rows - overall, by grp_low_res (IR low_res_flag = module short
  side < 40 px; PLAN: large modules are separated by strip-through vs multi-blob vs half crack, low-res ones rely on
  cross-modal status + relative rise) and in the round-trip domain (IR val GT rows with their round-trip v2 columns);
  ['ablations'][name]: the same table for refits without some features (clf.ablations: no_low_res_flag, no_v2_geo,
  no_abs_size, no_geometry, no_v2, no_rt_twins). Caveat: on train cause == group == module size (hotspot_0/3 only
  G04, hotspot_2 only G03, hotspot_1 = G02 + 7 G01 and 96 % low-res), so geometry / size gains are partly scene
  identification and the rare causes are single physical arrays seen in every fold (optimistic OOF).
Outputs
  checkpoints/vlm_reason/cause_clf_{mod}_fold{k}.pkl   {models, features, classes, kind, counts}
  checkpoints/vlm_reason/cause_clf_{mod}_calib.json     {kind, temperature, metrics}
  oof/stage4_clf_probs.parquet, test_preds/stage4_clf_probs.parquet
      ids + label, fold, cause, clf_cause_probs (calibrated, chosen kind), clf_hgb, clf_lr (raw JSON)
  diagnostics/stage4_report.json['clf']
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import reasonbank as rb  # noqa: E402
import stage4_common as S  # noqa: E402
import stage4_features as SF  # noqa: E402

KINDS = ("hgb", "lr", "blend")


# ============================================================================= metrics / calibration
def nll(P: np.ndarray, y: np.ndarray, eps: float = 1e-6) -> float:
    return float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], eps, 1.0)))) if len(y) else float("nan")


def temper(P: np.ndarray, T: float, eps: float = 1e-6) -> np.ndarray:
    L = np.log(np.clip(P, eps, 1.0)) / T
    L -= L.max(axis=1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(axis=1, keepdims=True)


def fit_temperature(P: np.ndarray, y: np.ndarray) -> float:
    from scipy.optimize import minimize_scalar
    if len(y) < 5:
        return 1.0
    r = minimize_scalar(lambda t: nll(temper(P, t), y), bounds=(0.2, 5.0), method="bounded")
    return float(r.x)


def cls_metrics(P: np.ndarray, y: np.ndarray, cids: list) -> dict:
    """accuracy, macro-F1 over all causes, per-cause recall / support, NLL."""
    from sklearn.metrics import f1_score
    if len(y) == 0:
        return {"n": 0}
    pred = P.argmax(1)
    rec = {}
    for k, c in enumerate(cids):
        m = y == k
        rec[c] = {"n": int(m.sum()), "recall": float((pred[m] == k).mean()) if m.any() else None,
                  "n_pred": int((pred == k).sum())}
    return {"n": int(len(y)), "acc": float((pred == y).mean()),
            "macro_f1": float(f1_score(y, pred, labels=list(range(len(cids))), average="macro", zero_division=0)),
            "nll": nll(P, y), "per_cause": rec}


def group_metrics(P: np.ndarray, y: np.ndarray, grp: np.ndarray, cids: list) -> dict:
    """cls_metrics overall and split by the low-res group (grp 1 = module short side < 40 px, 0 = larger)."""
    out = {"all": cls_metrics(P, y, cids)}
    for name, val in (("low_res", 1.0), ("high_res", 0.0)):
        m = grp == val
        if m.any():
            out[name] = cls_metrics(P[m], y[m], cids)
    return out


def recall_table(gm: dict) -> dict:
    """{group: {cause: recall}} compact view of group_metrics (None where the cause has no rows)."""
    return {g: {c: (None if v["recall"] is None else round(v["recall"], 4)) for c, v in m.get("per_cause", {}).items()}
            for g, m in gm.items()}


# ============================================================================= models
def _class_weights(y: np.ndarray, base: np.ndarray, K: int) -> np.ndarray:
    tot = np.array([base[y == k].sum() for k in range(K)])
    present = tot > 0
    w = np.zeros_like(base)
    for k in np.flatnonzero(present):
        w[y == k] = base[y == k] * (base.sum() / (present.sum() * tot[k]))
    return w


class FoldModel:
    """HGB + LR fitted on one fold-train set; predicts full-K probability matrices (absent classes -> eps)."""

    def __init__(self, mod: str, fold: int, features: list, cids: list, params: dict):
        self.mod, self.fold, self.features, self.cids, self.params = mod, fold, features, cids, params
        self.models: dict = {}
        self.present: list = []
        self.counts: dict = {}

    def fit(self, X: np.ndarray, y: np.ndarray, base_w: np.ndarray, n_gt_per_class: dict):
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        K = len(self.cids)
        self.present = sorted(set(int(v) for v in y))
        self.counts = {self.cids[k]: int(n_gt_per_class.get(k, 0)) for k in range(K)}
        w = _class_weights(y, base_w, K)
        if len(self.present) == 1:              # degenerate fold (smoke): constant model
            self.models = {}
            return self
        hp = dict(self.params["hgb"])
        hgb = HistGradientBoostingClassifier(random_state=S.seed() + self.fold, early_stopping=False, **hp)
        hgb.fit(X, y, sample_weight=w)
        lr = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                           LogisticRegression(C=float(self.params["lr_C"]), max_iter=5000))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lr.fit(X, y, logisticregression__sample_weight=w)
        self.models = {"hgb": hgb, "lr": lr}
        return self

    def _full(self, P_sub: np.ndarray, classes) -> np.ndarray:
        eps = float(self.params["eps"])
        out = np.full((P_sub.shape[0], len(self.cids)), eps)
        for j, k in enumerate(classes):
            out[:, int(k)] += P_sub[:, j]
        return out / out.sum(1, keepdims=True)

    def predict(self, X: np.ndarray) -> dict:
        n, K = len(X), len(self.cids)
        if not self.models:
            P = self._full(np.ones((n, 1)), self.present) if self.present else np.full((n, K), 1.0 / K)
            return {k: P for k in KINDS}
        ph = self._full(self.models["hgb"].predict_proba(X), self.models["hgb"].classes_)
        pl = self._full(self.models["lr"].predict_proba(X), self.models["lr"].classes_)
        pb = np.sqrt(ph * pl)
        pb /= pb.sum(1, keepdims=True)
        return {"hgb": ph, "lr": pl, "blend": pb}

    # pickled as a plain dict (sklearn objects inside) so any module can load it without this class in __main__
    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(dict(self.__dict__), f)

    @classmethod
    def load(cls, path: Path) -> "FoldModel":
        with open(path, "rb") as f:
            d = pickle.load(f)
        fm = cls(d["mod"], d["fold"], d["features"], d["cids"], d["params"])
        fm.__dict__.update(d)
        return fm

    def fold_kind(self, want: str) -> str:
        """Kind used for this fold under clf.model (auto is resolved later on OOF)."""
        if want == "hgb":
            rare = min(self.counts.values()) if self.counts else 0
            return "hgb" if (self.models and rare >= int(self.params["min_class_hgb"])) else "lr"
        return want


# ============================================================================= main logic
def _threads():
    """Cap OpenMP/BLAS threads: HGB's default all-core OpenMP pool collapses when other agents load the CPU."""
    from threadpoolctl import threadpool_limits
    return threadpool_limits(limits=int(S.s4()["clf"]["n_threads"]))


def _xy(df: pd.DataFrame, feats: list, cids: list):
    X = df[feats].to_numpy(dtype=np.float64)
    ci = {c: k for k, c in enumerate(cids)}
    y = np.array([ci.get(c, -1) if isinstance(c, str) else -1 for c in df["cause"]])
    return X, y


def model_features(oof: pd.DataFrame, mod: str, extra_drop=()) -> list:
    p = S.s4()["clf"]
    return SF.feature_columns(oof, mod, drop=tuple(p.get("drop_features") or ()) + tuple(extra_drop or ()))


def fit_fold(oof: pd.DataFrame, mod: str, fold: int, feats: list, rt_twins: bool = True) -> tuple:
    """Fit one fold model on the fold-train rows (GT + matched candidates [+ IR round-trip twins]).
    -> (FoldModel, n rows by source)"""
    p = S.s4()["clf"]
    cids = rb.clusters_for(C.ANOM[mod])
    tr_stems = set(S.fold_train_stems(fold))
    d = oof[(oof["mod"] == mod) & oof["stem"].isin(tr_stems) & oof["cause"].isin(cids)]
    d = d[(d["source"] == "gt") | (d["gt_iou"] >= float(p["cand_min_iou"]))]
    base = np.where(d["source"].to_numpy() == "gt", 1.0, float(p["cand_weight"]))
    n_rows = {"gt": int((d["source"] == "gt").sum()), "cand": int((d["source"] != "gt").sum()), "rt_twin": 0}
    # real GT instances per cause (twins excluded) -> HGB / LR fallback rule
    n_gt = d[d["source"] == "gt"]["cause"].map({c: k for k, c in enumerate(cids)}).value_counts().to_dict()
    tw = float(p.get("rt_twin_weight") or 0.0)
    if rt_twins and tw > 0 and mod == "IR":
        t = SF.rt_twin_rows(d[d["source"] == "gt"])
        if len(t):
            d = pd.concat([d, t], ignore_index=True)
            base = np.concatenate([base, np.full(len(t), tw)])
            n_rows["rt_twin"] = int(len(t))
    X, y = _xy(d, feats, cids)
    with _threads():
        fm = FoldModel(mod, fold, feats, cids, p).fit(X, y, base, n_gt)
    return fm, n_rows


def input_signature() -> dict:
    """Identity of the training inputs (feature tables + clf config): a stored fold model is reused only if it
    matches, so a resumed run never mixes models fitted on stale features."""
    import hashlib
    sig = {k: (p.stat().st_size, p.stat().st_mtime_ns) if p.exists() else None
           for k, p in (("feat_oof", S.FEAT["oof"]), ("feat_rt", S.FEAT_RT))}
    sig["clf_cfg"] = hashlib.md5(json.dumps(S.s4()["clf"], sort_keys=True, default=str).encode()).hexdigest()
    return {k: list(v) if isinstance(v, tuple) else v for k, v in sig.items()}


def train_fold(oof: pd.DataFrame, mod: str, fold: int, force: bool) -> FoldModel:
    path = S.clf_path(mod, fold)
    feats = model_features(oof, mod)
    sig = input_signature()
    if path.exists() and not force:
        fm = FoldModel.load(path)
        if list(fm.features) == list(feats) and getattr(fm, "input_sig", None) == sig:
            return fm
        print(f"  {mod} fold{fold}: features / inputs changed since the stored model -> refit")
    with C.timed(f"stage4_clf.{mod}.fold{fold}"):
        fm, n_rows = fit_fold(oof, mod, fold, feats, rt_twins=True)
    fm.n_rows = n_rows
    fm.input_sig = sig
    fm.save(path)
    print(f"  {mod} fold{fold}: rows {n_rows}, counts {fm.counts}, {len(feats)} features -> {path.name}")
    return fm


def _val_gt(oof: pd.DataFrame, mod: str, fold: int, cids: list) -> pd.DataFrame:
    val = set(S.fold_val_stems(fold))
    return oof[(oof["mod"] == mod) & oof["stem"].isin(val) & (oof["source"] == "gt") & oof["cause"].isin(cids)]


def eval_models(oof: pd.DataFrame, mod: str, fms: list, want: str) -> dict:
    """Per-cluster recall tables of fold models on their val GT rows (production kind policy per fold, uncalibrated):
    gray domain overall / by low-res group, IR round-trip domain, matched candidates."""
    cids = rb.clusters_for(C.ANOM[mod])
    P, Y, G, Pr, Yr, Gr = [], [], [], [], [], []
    for fm in fms:
        k = fm.fold_kind(want if want not in ("auto",) else "hgb")
        d = _val_gt(oof, mod, fm.fold, cids)
        if d.empty:
            continue
        X, y = _xy(d, fm.features, cids)
        P.append(fm.predict(X)[k])
        Y.append(y)
        G.append(d["grp_low_res"].to_numpy(np.float64))
        if mod == "IR":
            t = SF.rt_twin_rows(d)
            if len(t):
                Xr, yr = _xy(t, fm.features, cids)
                Pr.append(fm.predict(Xr)[k])
                Yr.append(yr)
                Gr.append(t["grp_low_res"].to_numpy(np.float64))
    if not P:
        return {}
    gm = group_metrics(np.concatenate(P), np.concatenate(Y), np.concatenate(G), cids)
    out = {"recall": recall_table(gm), "acc": {g: round(m["acc"], 4) for g, m in gm.items() if "acc" in m},
           "macro_f1": {g: round(m["macro_f1"], 4) for g, m in gm.items() if "macro_f1" in m},
           "n": {g: m["n"] for g, m in gm.items()}}
    if Pr:
        gr = group_metrics(np.concatenate(Pr), np.concatenate(Yr), np.concatenate(Gr), cids)
        out["roundtrip"] = {"recall": recall_table(gr), "acc": {g: round(m["acc"], 4) for g, m in gr.items() if "acc" in m},
                            "macro_f1": {g: round(m["macro_f1"], 4) for g, m in gr.items() if "macro_f1" in m}}
    return out


def ablations(oof: pd.DataFrame, mod: str, folds: list, fms: list, want: str) -> dict:
    """Report-only refits without some feature groups (clf.ablations); 'full' = the production fold models."""
    p = S.s4()["clf"]
    out = {"full": {"n_features": len(fms[0].features), **eval_models(oof, mod, fms, want)}}
    base = set(fms[0].features)
    for name, spec in (p.get("ablations") or {}).items():
        spec = spec or {}
        feats = model_features(oof, mod, spec.get("drop") or ())
        twins = bool(spec.get("rt_twins", True))
        if set(feats) == base and (twins or mod != "IR"):          # twins only exist for IR
            out[name] = {"same_as_full": True}
            continue
        with C.timed(f"stage4_clf.{mod}.ablation.{name}"):
            am = [fit_fold(oof, mod, k, feats, rt_twins=twins)[0] for k in folds]
        out[name] = {"n_features": len(feats), "dropped": sorted(base - set(feats)),
                     **eval_models(oof, mod, am, want)}
    return out


def test_emb_variants(dt: pd.DataFrame, feats: list) -> tuple:
    """[dt with emb_* replaced by the embedding under Stage-3 fold model f, for every f] (or [dt] when the model does
    not use emb_* / the per-fold table is missing) + info.  Rows absent from the per-fold table keep the fold-mean
    embedding of crop_cls_probs."""
    emb_cols = [c for c in feats if c.startswith("emb_")]
    path = S.UP[("test", "crop_emb_folds")]
    if not emb_cols or dt.empty:
        return [dt], {"mode": "no_emb_features" if not emb_cols else "no_rows"}
    if not path.exists():
        print(f"  WARNING: {path} missing -> test rows use the fold-mean (shrunk) Stage-3 embedding")
        return [dt], {"mode": "fold_mean_embedding (per-fold table missing)"}
    keys = ["key", "source", "cand_id", "gt_idx"]
    ef = C.load_df(path)
    ef = ef[ef["key"].isin(set(dt["key"]))]
    out, cover = [], {}
    base = dt.reset_index(drop=True)
    for f, g in ef.groupby("s3_fold", sort=True):
        m = base[keys].merge(g[keys + emb_cols], on=keys, how="left")
        v = base.copy()
        hit = m[emb_cols[0]].notna().to_numpy()
        for c in emb_cols:
            v.loc[hit, c] = m.loc[hit, c].to_numpy()
        cover[int(f)] = float(hit.mean())
        out.append(v)
    if not out:
        return [dt], {"mode": "fold_mean_embedding (no rows in the per-fold table)"}
    return out, {"mode": "per_fold_embeddings", "s3_folds": sorted(cover), "row_coverage": cover}


def run(folds: list, force: bool, do_ablations: bool = True):
    oof = C.load_df(S.FEAT["oof"])
    test = C.load_df(S.FEAT["test"])
    p = S.s4()["clf"]
    want = str(p["model"])
    out_oof, out_test, rep = [], [], {"model": want, "folds": folds, "by_mod": {}}
    for mod in C.MODS:
        cids = rb.clusters_for(C.ANOM[mod])
        fms = [train_fold(oof, mod, k, force) for k in folds]
        # ---- OOF predictions (fold-k model on fold-k val rows)
        parts = []
        for fm in fms:
            val = set(S.fold_val_stems(fm.fold))
            d = oof[(oof["mod"] == mod) & oof["stem"].isin(val)].copy()
            if d.empty:
                continue
            X, _ = _xy(d, fm.features, cids)
            pr = fm.predict(X)
            fk = fm.fold_kind(want if want != "auto" else "hgb")
            for k in KINDS:
                d[f"_P_{k}"] = list(pr[k])
            d["_P_fold"] = list(pr[fk])
            d["_kind_fold"] = fk
            d["_model_fold"] = int(fm.fold)
            parts.append(d)
        if not parts:
            raise RuntimeError(f"no OOF rows for {mod} in folds {folds}")
        do = pd.concat(parts, ignore_index=True)
        is_gt = (do["source"] == "gt").to_numpy()
        _, y_all = _xy(do, fms[0].features, cids)
        ygt = y_all[is_gt]
        mets = {}
        for k in KINDS + ("fold",):
            P = np.stack(do[f"_P_{k}"].to_numpy())
            mets[k] = cls_metrics(P[is_gt], ygt, cids)
        if want == "auto":
            chosen = min(KINDS, key=lambda k: mets[k]["nll"])
            do["_P_use"] = do[f"_P_{chosen}"]
        else:
            chosen = want if want != "hgb" else "hgb(+lr fallback)"
            do["_P_use"] = do["_P_fold"]
        P_use = np.stack(do["_P_use"].to_numpy())
        T = fit_temperature(P_use[is_gt], ygt)                 # all OOF GT rows -> test
        # OOF rows: temperature cross-fitted on the other folds' GT rows (honest calibration of the OOF table)
        mf = do["_model_fold"].to_numpy()
        P_cal = np.zeros_like(P_use)
        T_fold = {}
        for k_ in np.unique(mf):
            tr = is_gt & (mf != k_) & (y_all >= 0)
            T_fold[int(k_)] = fit_temperature(P_use[tr], y_all[tr]) if tr.sum() >= 5 else T
            P_cal[mf == k_] = temper(P_use[mf == k_], T_fold[int(k_)])
        m_cand = (~is_gt) & (y_all >= 0)
        mets_cal = {"gt": cls_metrics(P_cal[is_gt], ygt, cids), "matched_cand": cls_metrics(P_cal[m_cand], y_all[m_cand], cids),
                    "gt_insample_temperature": cls_metrics(temper(P_use[is_gt], T), ygt, cids)}
        # ---- test: mean over (fold model x Stage-3 fold embedding) of each fold's kind, then temperature
        dt = test[test["mod"] == mod].copy()
        emb_info = {"mode": "no_rows"}
        if len(dt):
            variants, emb_info = test_emb_variants(dt, fms[0].features)
            dt = dt.reset_index(drop=True)
            acc = []
            for fm in fms:
                k = chosen if want == "auto" else fm.fold_kind(want)
                for dv in variants:
                    X, _ = _xy(dv, fm.features, cids)
                    pr = fm.predict(X)
                    acc.append((pr[k], pr["hgb"], pr["lr"]))
            Pt = np.mean([a[0] for a in acc], axis=0)
            dt["clf_cause_probs"] = [S.pjson(S.vdict(v, cids)) for v in temper(Pt, T)]
            dt["clf_hgb"] = [S.pjson(S.vdict(v, cids)) for v in np.mean([a[1] for a in acc], axis=0)]
            dt["clf_lr"] = [S.pjson(S.vdict(v, cids)) for v in np.mean([a[2] for a in acc], axis=0)]
            out_test.append(dt)
        do["clf_cause_probs"] = [S.pjson(S.vdict(v, cids)) for v in P_cal]
        do["clf_hgb"] = [S.pjson(S.vdict(v, cids)) for v in do["_P_hgb"]]
        do["clf_lr"] = [S.pjson(S.vdict(v, cids)) for v in do["_P_lr"]]
        out_oof.append(do)
        grp = do["grp_low_res"].to_numpy(np.float64)
        calib = {"kind": chosen, "temperature": T, "temperature_oof_by_fold": T_fold, "folds": folds,
                 "test_embeddings": emb_info,
                 "fold_kinds": {int(fm.fold): fm.fold_kind(want if want != "auto" else "hgb") for fm in fms},
                 "oof_gt_metrics_uncalibrated": mets, "oof_metrics_calibrated": mets_cal,
                 "oof_gt_recall_by_low_res": recall_table(group_metrics(P_cal[is_gt], ygt, grp[is_gt], cids)),
                 "n_features": len(fms[0].features), "features": list(fms[0].features),
                 "train_rows": {int(fm.fold): getattr(fm, "n_rows", None) for fm in fms},
                 "drop_features": list(p.get("drop_features") or [])}
        C.write_json(S.CKPT_DIR / f"cause_clf_{mod}_calib.json", calib)
        if do_ablations:
            calib["ablations"] = ablations(oof, mod, folds, fms, want)
            for name, a in calib["ablations"].items():
                if "recall" in a:
                    print(f"  [{mod} {name:16s}] recall {a['recall'].get('all')}  low-res {a['recall'].get('low_res')}"
                          f"  rt {(a.get('roundtrip') or {}).get('recall', {}).get('all')}")
        rep["by_mod"][mod] = calib
        print(f"{mod}: kind={chosen} T={T:.3f}  OOF-GT acc={mets_cal['gt'].get('acc', float('nan')):.3f} "
              f"macroF1={mets_cal['gt'].get('macro_f1', float('nan')):.3f} nll={mets_cal['gt'].get('nll', float('nan')):.3f}"
              f"  | hgb nll={mets['hgb'].get('nll', float('nan')):.3f} lr nll={mets['lr'].get('nll', float('nan')):.3f}"
              f" blend nll={mets['blend'].get('nll', float('nan')):.3f}")
    cols = S.ID_COLS + ["label", "fold", "cause", "clf_cause_probs", "clf_hgb", "clf_lr"]
    oo = pd.concat(out_oof, ignore_index=True)[cols]
    C.save_df(oo, S.CLF["oof"])
    if out_test:
        C.save_df(pd.concat(out_test, ignore_index=True)[cols], S.CLF["test"])
    S.report_update("clf", rep)
    n_all = int(C.cfg().get("n_folds", C.N_FOLDS))
    if not C.SMOKE and sorted(folds) == list(range(n_all)):
        C.mark_done(S.done_flag("CLF"), {m: {"kind": rep["by_mod"][m]["kind"],
                                             "acc": rep["by_mod"][m]["oof_metrics_calibrated"]["gt"].get("acc")}
                                         for m in rep["by_mod"]})
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", default=None, help="comma list (default: all folds)")
    ap.add_argument("--force", action="store_true", help="refit fold models even if their pkl exists")
    ap.add_argument("--skip-ablations", action="store_true", help="no report-only ablation refits")
    args = ap.parse_args()
    C.seed_everything(S.seed())
    with _threads():
        run(S.parse_folds(args.folds), args.force, not args.skip_ablations)


if __name__ == "__main__":
    main()
