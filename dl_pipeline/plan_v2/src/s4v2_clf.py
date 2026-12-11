# -*- coding: utf-8 -*-
"""Stage 4 / step S4_clf (WP-F, SCHEMAS_V2.md section 8.2): IR cause classifier on the strict folds.

    python src/s4v2_clf.py [--folds 0,1,..] [--force] [--skip-ablations]

Resumable: the step is a no-op (tables, models and their mtimes untouched) while its inputs - the two feature-table
builds, the strict folds, the clf config - are unchanged; --force refits and rewrites.

Model: v1 `stage4_clf.FoldModel` (HGB, LR fallback when a cause has < clf.min_class_hgb fold-train GT objects) per
strict fold on the fold-train rows of oof/stage4_features (rows whose strict fold != k): GT rows of BOTH views (agc rows x clf.twin_weight) +
matched OOF candidates (gt_iou >= clf.cand_min_iou, x clf.cand_weight). Features = s4v2_features.feature_columns
minus clf.drop_features (module-count, absolute-size, embedding and t_ columns: the "module count = G02 = 隱裂"
shortcut carriers). OOF rows of fold k are predicted by the fold-k model (it never saw their scene segment); the
temperature is cross-fitted (other folds' GT rows); test rows = mean over the fold models, tempered with the
all-fold temperature. No Stage-3 fold-embedding variants (embeddings are dropped).
Outputs
    {oof,test_preds}/stage4_clf_probs.parquet   ID_COLS + view, domain, label, fold, cause, clf_cause_probs,
                                                clf_hgb, clf_lr, filled, fill_id
    checkpoints/vlm_reason_v2/cause_clf_IR_fold{k}.pkl, cause_clf_IR_calib.json
    diagnostics/stage4_v2_report.json['clf']    accuracy / macro-F1 / per-cause recall per view, per strict fold and
                                                per ablation (clf.ablations); rows with xm_e and argmax hotspot_1
`predict_rows(df)` is the entry point of S5_fill (stored fold models + calibration). CPU only.
"""
from __future__ import annotations

import v2common as V  # noqa: I001  (first project import, rule R2)

import argparse
import hashlib
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

import s4v2_common as S  # noqa: E402
import s4v2_features as F  # noqa: E402

import stage4_clf as SC  # noqa: E402  (v1: FoldModel, fit_temperature, temper, cls_metrics)

C = V.C
OUT_COLS = S.ID_COLS + ["view", "domain", "label", "fold", "cause", "clf_cause_probs", "clf_hgb", "clf_lr", "filled",
                        "fill_id"]
COUNT_COLS = ["i_n_mod", "i_n_mod_soft", "pair_n_mod", "pair_mod_ratio"]
ABLATIONS = {                                              # name -> (drop_features edit)
    "none": lambda d: list(d),
    "keep_emb": lambda d: [x for x in d if x != "emb_"],
    "keep_count": lambda d: [x for x in d if x not in COUNT_COLS],
    "no_pair": lambda d: list(d) + ["pair_", "pc_"],
}


def _threads(p: dict):
    """Cap OpenMP / BLAS threads (HGB's all-core pool collapses when the CPU is shared with dataloaders)."""
    from threadpoolctl import threadpool_limits
    return threadpool_limits(limits=int(p.get("n_threads", 4)))


def _xy(df: pd.DataFrame, feats: list, ids: list) -> tuple:
    X = df.reindex(columns=feats).to_numpy(dtype=np.float64)
    ci = {c: k for k, c in enumerate(ids)}
    y = np.array([ci.get(c, -1) if isinstance(c, str) else -1 for c in df["cause"]], dtype=np.int64)
    return X, y


def model_features(oof: pd.DataFrame, p: dict, drop=None) -> list:
    return F.feature_columns(oof, drop=tuple(p.get("drop_features") or ()) if drop is None else tuple(drop))


def train_rows(oof: pd.DataFrame, fold: int, p: dict) -> tuple:
    """Fold-train rows with a cause + their base sample weights: every OOF row whose STRICT fold (`fold` column =
    V.fold_of()[stem]) differs from `fold`. In a full run this is exactly V.fold_lists(fold)[0]; in a SMOKE run the
    cut train list of V.fold_lists shares almost no stem with the images that carry OOF rows (the cut val lists of
    the smoke folds), which would leave every fold model constant - the fold column keeps the smoke meaningful and
    is leak-free by construction (a row of fold k never trains the fold-k model)."""
    ids = S.cids()
    fo = pd.to_numeric(oof["fold"], errors="coerce")
    d = oof[(fo >= 0) & (fo != int(fold)) & oof["cause"].isin(ids)]
    d = d[(d["source"] == "gt") | (d["gt_iou"].fillna(0.0) >= float(p["cand_min_iou"]))]
    w = np.where(d["source"].to_numpy() == "gt", 1.0, float(p["cand_weight"]))
    w = w * np.where(d["view"].to_numpy() == "agc", float(p["twin_weight"]), 1.0)
    g = d[(d["source"] == "gt") & (d["view"] == "orig")]
    n_gt = {ids.index(c): int(n) for c, n in g["cause"].value_counts().items()}
    n_rows = {"gt_orig": int(len(g)), "gt_agc": int(((d["source"] == "gt") & (d["view"] == "agc")).sum()),
              "cand_orig": int(((d["source"] != "gt") & (d["view"] == "orig")).sum()),
              "cand_agc": int(((d["source"] != "gt") & (d["view"] == "agc")).sum())}
    return d, w, n_gt, n_rows


def fit_fold(oof: pd.DataFrame, fold: int, feats: list, p: dict) -> "SC.FoldModel":
    ids = S.cids()
    d, w, n_gt, n_rows = train_rows(oof, fold, p)
    X, y = _xy(d, feats, ids)
    fm = SC.FoldModel(S.MOD, int(fold), list(feats), ids, p)
    if len(set(y.tolist())) < 2:                           # degenerate fold (smoke): constant / uniform model
        fm.present = sorted(set(int(v) for v in y))
        fm.counts = {ids[k]: int(n_gt.get(k, 0)) for k in range(len(ids))}
        fm.models = {}
        print(f"[s4v2_clf] WARN fold {fold}: {len(y)} train rows with {len(fm.present)} cause(s) -> constant model",
              flush=True)
    else:
        fm.fit(X, y, w, n_gt)
    fm.n_rows = n_rows
    return fm


def input_signature(p: dict) -> dict:
    """Identity of the training inputs: a stored fold model is reused only when the feature table, the strict folds
    and the clf config are unchanged."""
    st = S.FEAT["oof"].stat() if S.FEAT["oof"].exists() else None
    fp = V.folds_path()
    return {"feat_oof": [st.st_size, st.st_mtime_ns] if st else None,
            "folds": [fp.stat().st_size, fp.stat().st_mtime_ns] if fp.exists() else None,
            "smoke": bool(V.SMOKE),
            "clf_cfg": hashlib.md5(json.dumps(p, sort_keys=True, default=str).encode()).hexdigest()}


def save_model(fm: "SC.FoldModel", path) -> None:
    """Atomic write of a fold model (v1 FoldModel.save writes in place: a process killed mid-write would leave a
    truncated pickle that every later run trips over)."""
    path = V.guard_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        fm.save(tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def load_model(path):
    """Stored fold model, or None (with a message) when the file cannot be unpickled (truncated / foreign file)."""
    try:
        return SC.FoldModel.load(path)
    except (pickle.UnpicklingError, EOFError, KeyError, AttributeError, ImportError, IndexError, ValueError) as e:
        print(f"[s4v2_clf] WARN {path} is unreadable ({type(e).__name__}: {e})", flush=True)
        return None


def train_fold(oof: pd.DataFrame, fold: int, feats: list, p: dict, force: bool) -> "SC.FoldModel":
    path = S.clf_path(fold)
    sig = input_signature(p)
    if path.exists() and not force:
        fm = load_model(path)
        if fm is not None and list(fm.features) == list(feats) and getattr(fm, "input_sig", None) == sig:
            return fm
        print(f"[s4v2_clf] fold {fold}: stored model unreadable or features / inputs changed -> refit", flush=True)
    with V.timed(f"s4v2_clf.fold{fold}"):
        fm = fit_fold(oof, fold, feats, p)
    fm.input_sig = sig
    save_model(fm, path)
    print(f"[s4v2_clf] fold {fold}: rows {fm.n_rows}, GT per cause {fm.counts}, {len(feats)} features -> {path.name}",
          flush=True)
    return fm


def _kind(fm, want: str) -> str:
    return fm.fold_kind(want if want != "auto" else "hgb")


def predict_models(fms: list, df: pd.DataFrame, want: str, chosen: str | None = None) -> dict:
    """Mean over fold models of each model's kind -> {"use", "hgb", "lr"} (n, K) matrices."""
    ids = S.cids()
    acc = {"use": [], "hgb": [], "lr": []}
    for fm in fms:
        X, _ = _xy(df, fm.features, ids)
        pr = fm.predict(X)
        acc["use"].append(pr[chosen if (want == "auto" and chosen) else _kind(fm, want)])
        acc["hgb"].append(pr["hgb"])
        acc["lr"].append(pr["lr"])
    return {k: np.mean(v, axis=0) for k, v in acc.items()}


def _metrics_by(P: np.ndarray, y: np.ndarray, grp, ids: list) -> dict:
    out = {}
    for g in sorted(set(grp.tolist())):
        m = (grp == g) & (y >= 0)
        if m.any():
            out[str(g)] = SC.cls_metrics(P[m], y[m], ids)
    return out


def oof_predict(oof: pd.DataFrame, fms: list, want: str) -> pd.DataFrame:
    """Fold-k model on the rows of strict fold k (`fold` column). Rows of folds without a model (smoke / --folds)
    are dropped."""
    ids = S.cids()
    parts = []
    for fm in fms:
        d = oof[oof["fold"] == fm.fold].copy()
        if d.empty:
            continue
        X, _ = _xy(d, fm.features, ids)
        pr = fm.predict(X)
        for k in SC.KINDS:
            d[f"_P_{k}"] = list(pr[k])
        d["_P_fold"] = list(pr[_kind(fm, want)])
        d["_model_fold"] = int(fm.fold)
        parts.append(d)
    if not parts:
        raise RuntimeError(f"s4v2_clf: no OOF rows in strict folds {[fm.fold for fm in fms]} "
                           f"(folds present: {sorted(set(oof['fold'].tolist()))})")
    return pd.concat(parts, ignore_index=True)


def eval_ablation(oof: pd.DataFrame, folds: list, feats: list, p: dict, want: str) -> dict:
    ids = S.cids()
    fms = [fit_fold(oof, k, feats, p) for k in folds]
    do = oof_predict(oof, fms, want)
    _, y = _xy(do, feats, ids)
    P = np.stack(do["_P_fold"].to_numpy())
    gt = (do["source"] == "gt").to_numpy() & (y >= 0)
    out = {"n_features": len(feats)}
    for view in V.VIEWS:
        m = gt & (do["view"] == view).to_numpy()
        if m.any():
            cm = SC.cls_metrics(P[m], y[m], ids)
            out[view] = {"n": cm["n"], "acc": round(cm["acc"], 4), "macro_f1": round(cm["macro_f1"], 4),
                         "recall": {c: (None if v["recall"] is None else round(v["recall"], 4))
                                    for c, v in cm["per_cause"].items()}}
    return out


def load_models() -> tuple:
    """(fold models, calibration dict) written by `run` - used by S5_fill."""
    if not S.CLF_CALIB.exists():
        raise FileNotFoundError(f"{S.CLF_CALIB} missing - produced by step S4_clf (python src/s4v2_clf.py)")
    cal = V.read_json(S.CLF_CALIB)
    fms = []
    for k in cal["folds"]:
        if not S.clf_path(k).exists():
            raise FileNotFoundError(f"{S.clf_path(k)} missing - produced by step S4_clf")
        fm = load_model(S.clf_path(k))
        if fm is None:
            raise RuntimeError(f"{S.clf_path(k)} cannot be loaded - re-run step S4_clf (python src/s4v2_clf.py)")
        fms.append(fm)
    return fms, cal


def predict_rows(df: pd.DataFrame) -> pd.DataFrame:
    """clf_cause_probs / clf_hgb / clf_lr (JSON strings) of arbitrary Stage-4 feature rows with the stored fold
    models and the all-fold temperature (the test-row rule)."""
    fms, cal = load_models()
    out = pd.DataFrame(index=df.index)
    if df.empty:
        for c in ("clf_cause_probs", "clf_hgb", "clf_lr"):
            out[c] = pd.Series(dtype=object)
        return out
    p = S.p4("clf")
    with _threads(p):
        pr = predict_models(fms, df, str(cal["model"]), cal.get("chosen_kind"))
    out["clf_cause_probs"] = S.pjson_rows(SC.temper(pr["use"], float(cal["temperature"])))
    out["clf_hgb"] = S.pjson_rows(pr["hgb"])
    out["clf_lr"] = S.pjson_rows(pr["lr"])
    return out


def _table(d: pd.DataFrame) -> pd.DataFrame:
    d = S.with_fill_cols(d)
    if "label" not in d.columns:
        d["label"] = S.LABEL
    return d[OUT_COLS].reset_index(drop=True)


def step_signature(p: dict, folds: list) -> dict:
    """Identity of everything the step's tables are computed from (S5_fill rows of the test table excluded: they
    are upserted with the stored models and must survive a re-run)."""
    return {"feat_oof": S.feature_build("oof"), "feat_test": S.feature_build("test"),
            "folds_file": S.stamp(V.folds_path()), "folds": [int(k) for k in folds], "smoke": bool(V.SMOKE),
            "clf_cfg": S.cfg_hash(p)}


def step_outputs(folds: list) -> list:
    return [S.CLF["oof"], S.CLF["test"], S.CLF_CALIB] + [S.clf_path(k) for k in folds]


def run(folds: list, force: bool, do_ablations: bool = True) -> dict:
    p = S.p4("clf")
    ids = S.cids()
    want = str(p["model"])
    if want not in SC.KINDS + ("auto",):
        raise ValueError(f"stage4.clf.model must be one of {SC.KINDS + ('auto',)}, got {want!r}")
    sig = step_signature(p, folds)
    if not force and None not in (sig["feat_oof"], sig["feat_test"]) and S.done_current("clf", sig, step_outputs(folds)) \
            and (S.done_read("clf").get("ablations") or not do_ablations):
        print(f"[s4v2_clf] {S.CLF['oof'].name} / {S.CLF['test'].name} are current (inputs unchanged; --force redoes "
              f"the step)", flush=True)
        return S.report_section("clf")
    S.done_clear("clf")
    oof = V.load_df(S.FEAT["oof"])
    test = V.load_df(S.FEAT["test"])
    oof = oof[~oof["filled"]] if "filled" in oof.columns else oof
    feats = model_features(oof, p)
    if not feats:
        raise RuntimeError("s4v2_clf: no usable feature column in oof/stage4_features")
    fms = [train_fold(oof, k, feats, p, force) for k in folds]
    do = oof_predict(oof, fms, want)
    _, y = _xy(do, feats, ids)
    is_gt = (do["source"] == "gt").to_numpy() & (y >= 0)
    mets = {k: SC.cls_metrics(np.stack(do[f"_P_{k}"].to_numpy())[is_gt], y[is_gt], ids) for k in SC.KINDS + ("fold",)}
    chosen = None
    if want == "auto":
        chosen = min(SC.KINDS, key=lambda k: mets[k].get("nll", float("inf")))
        P_use = np.stack(do[f"_P_{chosen}"].to_numpy())
    else:
        P_use = np.stack(do["_P_fold"].to_numpy())
    T = SC.fit_temperature(P_use[is_gt], y[is_gt])           # all OOF GT rows -> test rows
    mf = do["_model_fold"].to_numpy()
    P_cal = np.zeros_like(P_use)
    T_fold = {}
    for k in np.unique(mf):
        tr = is_gt & (mf != k)
        T_fold[int(k)] = SC.fit_temperature(P_use[tr], y[tr]) if int(tr.sum()) >= 5 else T
        P_cal[mf == k] = SC.temper(P_use[mf == k], T_fold[int(k)])
    do["clf_cause_probs"] = S.pjson_rows(P_cal)
    do["clf_hgb"] = S.pjson_rows(np.stack(do["_P_hgb"].to_numpy()))
    do["clf_lr"] = S.pjson_rows(np.stack(do["_P_lr"].to_numpy()))
    V.save_df(_table(do), S.CLF["oof"])
    # ---- test: mean over the fold models, all-fold temperature
    dt = test.reset_index(drop=True).copy()
    if len(dt):
        pr = predict_models(fms, dt, want, chosen)
        P_t = SC.temper(pr["use"], T)
        dt["clf_cause_probs"] = S.pjson_rows(P_t)
        dt["clf_hgb"] = S.pjson_rows(pr["hgb"])
        dt["clf_lr"] = S.pjson_rows(pr["lr"])
    else:
        P_t = np.zeros((0, len(ids)))
        for c in ("clf_cause_probs", "clf_hgb", "clf_lr"):
            dt[c] = pd.Series(dtype=object)
    V.save_df(_table(dt), S.CLF["test"])
    # ---- report
    view = do["view"].to_numpy()
    cand = (do["source"] != "gt").to_numpy() & (y >= 0)
    h1 = ids.index("hotspot_1") if "hotspot_1" in ids else None
    xm = {}
    if h1 is not None:
        xm["oof_gt"] = {v: {"n_xm_e": int((is_gt & (view == v) & do["xm_e"].to_numpy()).sum()),
                            "n_xm_e_argmax_hotspot_1": int((is_gt & (view == v) & do["xm_e"].to_numpy()
                                                            & (P_cal.argmax(1) == h1)).sum())} for v in V.VIEWS}
        if len(dt):
            xe = dt["xm_e"].to_numpy().astype(bool)
            xm["test"] = {"n_rows": int(len(dt)), "n_xm_e": int(xe.sum()),
                          "n_xm_e_argmax_hotspot_1": int((xe & (P_t.argmax(1) == h1)).sum()),
                          "argmax_counts": {ids[k]: int(n) for k, n in zip(*np.unique(P_t.argmax(1), return_counts=True))}}
    calib = {"model": want, "chosen_kind": chosen, "temperature": T, "temperature_oof_by_fold": T_fold,
             "folds": [int(k) for k in folds], "fold_kinds": {int(fm.fold): _kind(fm, want) for fm in fms},
             "n_features": len(feats), "features": list(feats), "drop_features": list(p.get("drop_features") or []),
             "train_rows": {int(fm.fold): getattr(fm, "n_rows", None) for fm in fms},
             "weights": {"cand_weight": float(p["cand_weight"]), "twin_weight": float(p["twin_weight"]),
                         "cand_min_iou": float(p["cand_min_iou"])}}
    V.write_json(S.CLF_CALIB, S.jclean(calib))
    rep = dict(calib)
    rep["oof_gt_uncalibrated"] = mets
    rep["oof_gt_by_view"] = {v: SC.cls_metrics(P_cal[is_gt & (view == v)], y[is_gt & (view == v)], ids)
                             for v in V.VIEWS if (is_gt & (view == v)).any()}
    rep["oof_matched_cand_by_view"] = {v: SC.cls_metrics(P_cal[cand & (view == v)], y[cand & (view == v)], ids)
                                       for v in V.VIEWS if (cand & (view == v)).any()}
    rep["oof_gt_by_fold"] = {v: _metrics_by(P_cal[is_gt & (view == v)], y[is_gt & (view == v)],
                                            mf[is_gt & (view == v)], ids) for v in V.VIEWS}
    rep["xm_e_vs_hotspot_1"] = xm
    rep["n_oof_rows"], rep["n_test_rows"] = int(len(do)), int(len(dt))
    dropped = int(len(oof) - len(do))
    if dropped:
        rep["oof_rows_without_fold_model"] = dropped
        print(f"[s4v2_clf] WARN {dropped} OOF rows belong to strict folds without a model ({folds}) and are not "
              f"in {S.CLF['oof'].name}", flush=True)
    if do_ablations:
        abl = {}
        for name in (p.get("ablations") or []):
            if name not in ABLATIONS:
                raise ValueError(f"stage4.clf.ablations: unknown entry {name!r} (known: {sorted(ABLATIONS)})")
            fa = model_features(oof, p, ABLATIONS[name](list(p.get("drop_features") or [])))
            if name != "none" and fa == feats:
                abl[name] = {"same_as_none": True}
                continue
            with V.timed(f"s4v2_clf.ablation.{name}"):
                abl[name] = eval_ablation(oof, folds, fa, p, want)
            print(f"[s4v2_clf] ablation {name:10s} n_feat {abl[name]['n_features']:3d} "
                  + " ".join(f"{v}: acc {abl[name][v]['acc']:.3f} mF1 {abl[name][v]['macro_f1']:.3f}"
                             for v in V.VIEWS if v in abl[name]), flush=True)
        rep["ablations"] = abl
    else:
        old = S.report_section("clf").get("ablations")
        if old:
            rep["ablations"] = old
    S.report_update("clf", S.jclean(rep))
    S.done_write("clf", sig, ablations=bool(do_ablations))
    for v, m in rep["oof_gt_by_view"].items():
        print(f"[s4v2_clf] OOF GT {v}: n {m['n']} acc {m['acc']:.3f} macroF1 {m['macro_f1']:.3f} nll {m['nll']:.3f}",
              flush=True)
    print(f"[s4v2_clf] T={T:.3f}; {len(do)} OOF rows -> {S.CLF['oof']}; {len(dt)} test rows -> {S.CLF['test']}",
          flush=True)
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", default=None, help="comma list of strict folds (default: the folds of the run)")
    ap.add_argument("--force", action="store_true", help="refit the fold models even if their pkl is current")
    ap.add_argument("--skip-ablations", action="store_true", help="no report-only ablation refits")
    args = ap.parse_args(argv)
    folds = V.run_folds() if not args.folds else [int(x) for x in args.folds.split(",") if x.strip() != ""]
    bad = [k for k in folds if k not in range(V.n_folds())]
    if bad or not folds:
        raise SystemExit(f"--folds: invalid {bad or args.folds!r} (0..{V.n_folds() - 1})")
    C.seed_everything(S.seed())
    p = S.p4("clf")
    with _threads(p):
        run(sorted(set(folds)), args.force, not args.skip_ablations)
    return 0


if __name__ == "__main__":
    sys.exit(main())
