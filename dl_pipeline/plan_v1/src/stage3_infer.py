# -*- coding: utf-8 -*-
"""Stage 3c (PLAN.md strategy 3): crop-classifier inference, cross-fold embedding, Stage-3 tables + diagnostics.

    flock /tmp/aicup_gpu.lock python src/stage3_infer.py --steps predict     # GPU: per-model predictions (resumable)
    python src/stage3_infer.py --steps assemble                               # CPU: tables + report
    python src/stage3_infer.py                                                # both

predict  for every trained (mod, arch, fold k) model, TTA (cfg stage3.tta, probabilities / softmax / features
         averaged over views) on
           oof    : fold-val images of k (GT objects + candidates)   -> the OOF rows of those images
           test   : all test candidates                               -> averaged over the fold models
           anchor : fixed train-GT subset (all anomalies + anchor_normals normals), identical for every model
         -> cache/scratch/stage3_preds/{MOD}_{arch}_fold{k}_{part}.npz
assemble embeddings: each fold model has its own feature space, so the penultimate features of the 5 fold models
         of an arch are first aligned on the anchor set with generalised (scaled orthogonal) Procrustes; OOF rows use
         their own fold's mapped features, test rows the mean of the mapped features of all folds; the archs are
         concatenated and PCA-32 is fit per modality on the train-GT OOF rows -> emb_0..emb_31.
         The fold-mean test embedding is shrunk by the imperfect alignment (non-shared components average out), so
         test_preds/crop_cls_emb_folds.parquet additionally holds every test row's embedding under EACH fold model
         (ids + s3_fold + emb_*; same PCA): Stage 4 predicts once per fold embedding and averages the probabilities,
         so its classifier (fitted on single-fold OOF embeddings) never sees the shrunk mean.
         Tabular-only baseline: sklearn HistGradientBoosting on [ctx_* + thermal_v2] (and ctx-only / v2-only
         ablations), trained per fold on the fold-train rows of every crop set (same folds as the CNNs) -> p_tab.
         Writes oof/crop_cls_probs.parquet and test_preds/crop_cls_probs.parquet (SCHEMAS.md: incl. thermal_v2
         FEATURE_COLS_IR + FEATURE_COLS_EO, 0.0 for the other modality, v2_score, p_vis, p_tab) and
         diagnostics/stage3_report.json: per mod/arch/fold AUPRC/AUROC/best-F1 (GT rows, candidate rows), cause
         acc / macro-F1, ensemble and TTA gain, FPs at the best-F1 threshold in G05-G12 vs the official baseline
         audit, detector-confidence-only vs classifier AUPRC on candidates, per-cause anomaly recall,
         fusion ablation (tabular-only HGB vs visual-only vs fused, AUPRC per modality; cause head fused vs visual),
         thermal_v2 signal on OOF rows (v2_score AUROC / AUPRC on candidates and GT rows, per group, exact
         within-image top-k hit rate per cause vs p_anom, single-feature AUROCs).
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import stage3_common as S  # noqa: E402

PARTS = ("oof", "test", "anchor")
INFER_SETS = ["gt", "oof", "test"]


# ============================================================================ row selection
def part_rows(df: pd.DataFrame, part: str, fold: int) -> np.ndarray:
    if part == "anchor":
        return anchor_rows(df)
    L = S.fold_lists(fold)
    if part == "oof":
        m = (df["split"] == "train") & (df["aug"] == "none") & df["stem"].isin(set(L["val"]))
    else:
        m = (df["split"] == "test") & df["stem"].isin(set(L["test"]))
    return np.nonzero(m.to_numpy())[0]


def anchor_rows(df: pd.DataFrame) -> np.ndarray:
    base = ((df["split"] == "train") & (df["source"] == "gt") & (df["aug"] == "none")).to_numpy()
    t = df["target"].to_numpy()
    pos, neg = np.nonzero(base & (t == 1))[0], np.nonzero(base & (t == 0))[0]
    rng = np.random.default_rng(S.seed() + 77)
    k = min(len(neg), int(S.s3()["anchor_normals"]))
    return np.sort(np.concatenate([pos, rng.choice(neg, k, replace=False)]) if k else pos)


# ============================================================================ predict (GPU)
def step_predict(args):
    import torch
    import reasonbank as R
    import stage3_model as M
    from stage3_train import gpu_lock
    torch.backends.cudnn.benchmark = True
    c = S.s3()
    tta = tuple(c["tta"])
    for mod in args.mods:
        df, paths = S.load_crop_table(mod, INFER_SETS)
        arrays = M.table_arrays(df, mod, R.clusters_for(C.ANOM[mod]))
        store = S.CropStore(paths)
        for arch in args.archs:
            for fold in args.folds:
                todo = [p for p in args.parts if args.force or not S.pred_path(mod, arch, fold, p).exists()]
                if not todo:
                    continue
                if not S.model_done(mod, arch, fold):
                    print(f"[predict {mod}/{arch}/fold{fold}] no trained model -> skip")
                    continue
                with gpu_lock(args.lock), C.timed(f"stage3/predict/{mod}/{arch}/fold{fold}"):
                    model, meta = M.load_checkpoint(S.ckpt_dir(mod, arch, fold) / "best.pt")
                    ib = int(c["archs"][arch].get("infer_batch", 2 * int(c["archs"][arch]["batch"])))
                    for part in todo:
                        rows = part_rows(df, part, fold)
                        t0 = time.time()
                        sp = M.PlanSampler()
                        sp.set_plan([(int(i), -1) for i in rows])
                        ld = M.make_loader(M.CropDataset(mod, store, arrays, train=False), sp, ib,
                                           int(args.workers if args.workers is not None else c["workers"]), False)
                        out = M.predict(model, ld, tta=tta, want_feats=True)
                        del ld
                        if not np.array_equal(out["idx"], rows):
                            raise RuntimeError("prediction order mismatch")
                        dst = S.pred_path(mod, arch, fold, part)
                        tmp = dst.with_name(dst.stem + ".tmp.npz")
                        np.savez(tmp, set=df["set"].to_numpy()[rows].astype(str), row=df["row"].to_numpy()[rows],
                                 p=out["p"].astype(np.float32), p_views=out["p_views"].astype(np.float32),
                                 cause=out["cause"].astype(np.float32), feat=out["feat"], tta=np.array(tta),
                                 p_vis=out["p_vis"].astype(np.float32),
                                 cause_vis=out["cause_vis"].astype(np.float32),
                                 p_tabnn=out["p_tabnn"].astype(np.float32))
                        os.replace(tmp, dst)
                        dt = time.time() - t0
                        print(f"   {part}: {len(rows)} rows x {len(tta)} views {dt:.0f}s "
                              f"({len(rows) * len(tta) / max(dt, 1e-6):.0f} crop-views/s)", flush=True)
                    del model
                    torch.cuda.empty_cache()


# ============================================================================ assemble (CPU)
def gpa(anchor: dict, iters: int = 8) -> tuple:
    """Generalised Procrustes on anchor features {fold: (n, d)} (same rows, same order).
    -> ({fold: (mu, scale, R)}, {fold: relative residual to the consensus})"""
    folds = sorted(anchor)
    X = {f: anchor[f].astype(np.float64) for f in folds}
    n, d = X[folds[0]].shape
    mu = {f: X[f].mean(axis=0) for f in folds}
    sc = {f: 1.0 / max(np.linalg.norm(X[f] - mu[f]) / np.sqrt(n), 1e-9) for f in folds}
    Xc = {f: (X[f] - mu[f]) * sc[f] for f in folds}
    R = {f: np.eye(d) for f in folds}
    ref = Xc[folds[0]]
    for _ in range(iters if len(folds) > 1 else 0):
        for f in folds:
            U, _, Vt = np.linalg.svd(Xc[f].T @ ref, full_matrices=False)
            R[f] = U @ Vt
        ref = np.mean([Xc[f] @ R[f] for f in folds], axis=0)
        ref = ref / max(np.linalg.norm(ref) / np.sqrt(n), 1e-9)
    resid = {f: float(np.linalg.norm(Xc[f] @ R[f] - ref) / max(np.linalg.norm(ref), 1e-9)) for f in folds}
    return {f: (mu[f], sc[f], R[f]) for f in folds}, resid


def _map(par, X):
    mu, sc, R = par
    return ((X.astype(np.float64) - mu) * sc) @ R


def _load(mod, arch, fold, part):
    p = S.pred_path(mod, arch, fold, part)
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in z.files}


TAB_VARIANTS = ("ctx+v2", "ctx", "v2")


def _tab_cols(mod: str, variant: str) -> list:
    return {"ctx+v2": S.TAB_COLS[mod], "ctx": S.CTX_COLS[mod], "v2": S.FEAT_COLS[mod]}[variant]


def tab_baseline(mod: str, df: pd.DataFrame, folds: list) -> tuple:
    """Tabular-only HistGradientBoosting baseline, fold-honest like the CNNs: for each fold k fit on the fold-train
    rows of EVERY crop set (GT objects, OOF candidates, round-trip / glare twins; target >= 0; normals capped at
    tab_hgb.max_normals with inverse-rate weights) and predict the fold-val OOF rows and the test rows (mean over
    folds) of `df`.  Variants: ctx+v2 (-> p_tab), ctx only, thermal_v2 only.
    -> ({variant: p aligned with df (NaN where not predicted)}, report)"""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits
    hc = S.s3()["tab_hgb"]
    n = len(df)
    out = {v: np.full(n, np.nan) for v in TAB_VARIANTS}
    tsum = {v: np.zeros(n) for v in TAB_VARIANTS}
    tcnt = np.zeros(n)
    if not folds:
        return out, {"folds": []}
    full, _ = S.load_crop_table(mod)
    y = full["target"].to_numpy()
    Xf = {v: full[_tab_cols(mod, v)].to_numpy(np.float32) for v in TAB_VARIANTS}
    Xd = {v: df[_tab_cols(mod, v)].to_numpy(np.float32) for v in TAB_VARIANTS}
    rep = {"params": hc, "folds": {}, "sets": sorted(full["set"].unique().tolist())}
    t0 = time.time()
    for f in folds:
        L = S.fold_lists(f)
        tr = ((full["split"] == "train") & full["stem"].isin(set(L["train"]))).to_numpy() & (y >= 0)
        pos, neg = np.nonzero(tr & (y == 1))[0], np.nonzero(tr & (y == 0))[0]
        if not len(pos) or not len(neg):
            rep["folds"][str(f)] = "skipped (one class)"
            continue
        rng = np.random.default_rng(S.seed() + 500 + f)
        k = min(len(neg), int(hc["max_normals"]))
        negs = np.sort(rng.choice(neg, k, replace=False)) if k < len(neg) else neg
        rows = np.concatenate([pos, negs])
        w = np.concatenate([np.ones(len(pos)), np.full(len(negs), len(neg) / max(len(negs), 1))])
        va = ((df["split"] == "train") & (df["aug"] == "none") & df["stem"].isin(set(L["val"]))).to_numpy()
        te = ((df["split"] == "test") & df["stem"].isin(set(L["test"]))).to_numpy()
        for v in TAB_VARIANTS:
            clf = HistGradientBoostingClassifier(
                max_iter=int(hc["max_iter"]), learning_rate=float(hc["learning_rate"]),
                max_leaf_nodes=int(hc["max_leaf_nodes"]), min_samples_leaf=int(hc["min_samples_leaf"]),
                l2_regularization=float(hc["l2_regularization"]), early_stopping=False, random_state=S.seed() + f)
            with threadpool_limits(limits=int(hc["threads"])):
                clf.fit(Xf[v][rows], y[rows], sample_weight=w)
                if va.any():
                    out[v][va] = clf.predict_proba(Xd[v][va])[:, 1]
                if te.any():
                    tsum[v][te] += clf.predict_proba(Xd[v][te])[:, 1]
        tcnt[te] += 1
        rep["folds"][str(f)] = {"train_pos": int(len(pos)), "train_neg": int(len(neg)), "neg_used": int(len(negs)),
                                "oof_rows": int(va.sum()), "test_rows": int(te.sum())}
    for v in TAB_VARIANTS:
        m = tcnt > 0
        out[v][m] = tsum[v][m] / tcnt[m]
    rep["sec"] = round(time.time() - t0, 1)
    return out, rep


def assemble_mod(mod: str, archs: list, allow_partial: bool):
    import reasonbank as R
    df, _ = S.load_crop_table(mod, INFER_SETS)
    cids = R.clusters_for(C.ANOM[mod])
    n, K = len(df), len(cids)
    pos = {(s, int(r)): i for i, (s, r) in enumerate(zip(df["set"].to_numpy(), df["row"].to_numpy()))}
    ix = lambda z: np.array([pos[(s, int(r))] for s, r in zip(z["set"], z["row"])], np.int64)  # noqa: E731
    per_arch, align_info, folds_used = {}, {}, {}
    for arch in archs:
        P = np.full(n, np.nan)
        P0 = np.full(n, np.nan)                      # un-augmented view only (TTA gain diagnostics)
        CP = np.full((n, K), np.nan)
        Pv, CPv = np.full(n, np.nan), np.full((n, K), np.nan)      # visual-only (null tabular embedding)
        Pt, pt2_sum = np.full(n, np.nan), np.zeros(n)              # auxiliary tab-only head (tabular NN)
        feats_oof, feats_test, anchor = {}, {}, {}
        pt_sum, ct_sum, nt = np.zeros(n), np.zeros((n, K)), np.zeros(n)
        pv_sum, cv_sum = np.zeros(n), np.zeros((n, K))
        P_fold = {}
        for f in range(C.N_FOLDS):
            zo, zt, za = _load(mod, arch, f, "oof"), _load(mod, arch, f, "test"), _load(mod, arch, f, "anchor")
            if zo is None or zt is None or za is None:
                continue
            io, it = ix(zo), ix(zt)
            P[io], P0[io], CP[io] = zo["p"], zo["p_views"][:, 0], zo["cause"]
            Pv[io] = zo.get("p_vis", np.full(len(io), np.nan))
            CPv[io] = zo.get("cause_vis", np.full((len(io), K), np.nan))
            Pt[io] = zo.get("p_tabnn", np.full(len(io), np.nan))
            pt2_sum[it] += zt.get("p_tabnn", np.full(len(it), np.nan))
            P_fold[f] = io
            pt_sum[it] += zt["p"]
            ct_sum[it] += zt["cause"]
            pv_sum[it] += zt.get("p_vis", np.full(len(it), np.nan))
            cv_sum[it] += zt.get("cause_vis", np.full((len(it), K), np.nan))
            nt[it] += 1
            feats_oof[f], feats_test[f], anchor[f] = (io, zo["feat"]), (it, zt["feat"]), (ix(za), za["feat"])
        if not feats_oof:
            continue
        folds_used[arch] = sorted(feats_oof)
        if len(feats_oof) < C.N_FOLDS and not (allow_partial or C.SMOKE):
            raise RuntimeError(f"{mod}/{arch}: only folds {sorted(feats_oof)} predicted (use --allow-partial)")
        tm = nt > 0
        P[tm] = pt_sum[tm] / nt[tm]
        P0[tm] = P[tm]
        CP[tm] = ct_sum[tm] / nt[tm][:, None]
        Pv[tm] = pv_sum[tm] / nt[tm]
        Pt[tm] = pt2_sum[tm] / nt[tm]
        CPv[tm] = cv_sum[tm] / nt[tm][:, None]
        a_rows = [anchor[f][0] for f in sorted(anchor)]
        if any(not np.array_equal(a_rows[0], r) for r in a_rows[1:]):
            raise RuntimeError("anchor rows differ between fold models")
        par, resid = gpa({f: anchor[f][1] for f in anchor})
        d = next(iter(anchor.values()))[1].shape[1]
        Fm = np.full((n, d), np.nan, np.float32)
        for f, (io, fe) in feats_oof.items():
            Fm[io] = _map(par[f], fe)
        acc, cnt = np.zeros((n, d)), np.zeros(n)
        Ft = {}                                       # per fold model: (test rows, mapped features)
        for f, (it, fe) in feats_test.items():
            mf = _map(par[f], fe)
            Ft[f] = (it, mf.astype(np.float32))
            acc[it] += mf
            cnt[it] += 1
        Fm[cnt > 0] = (acc[cnt > 0] / cnt[cnt > 0][:, None]).astype(np.float32)
        per_arch[arch] = {"P": P, "P0": P0, "CP": CP, "F": Fm, "P_fold": P_fold, "Pv": Pv, "CPv": CPv, "Pt": Pt,
                          "F_test_fold": Ft}
        align_info[arch] = {"folds": sorted(anchor), "residual": resid, "n_anchor": int(len(a_rows[0]))}
    if not per_arch:
        return None, None
    # ---- ensemble
    Ps = np.stack([per_arch[a]["P"] for a in per_arch], 1)
    have = np.isfinite(Ps).any(axis=1)
    p_anom = np.full(n, np.nan)
    p_anom[have] = np.nanmean(Ps[have], axis=1)
    CPs = np.stack([per_arch[a]["CP"] for a in per_arch], 0)          # (n_arch, n, K)
    cp = np.full((n, K), np.nan)
    hc = np.isfinite(CPs).all(axis=2).any(axis=0)
    cp[hc] = np.nanmean(CPs[:, hc], axis=0)
    cp[hc] /= np.maximum(cp[hc].sum(axis=1, keepdims=True), 1e-12)
    Pvs = np.stack([per_arch[a]["Pv"] for a in per_arch], 1)
    p_vis = np.full(n, np.nan)
    hv = np.isfinite(Pvs).any(axis=1)
    p_vis[hv] = np.nanmean(Pvs[hv], axis=1)
    CPvs = np.stack([per_arch[a]["CPv"] for a in per_arch], 0)
    cpv = np.full((n, K), np.nan)
    hcv = np.isfinite(CPvs).all(axis=2).any(axis=0)
    cpv[hcv] = np.nanmean(CPvs[:, hcv], axis=0)
    # ---- tabular-only baseline (same folds as the CNN predictions)
    tab_folds = sorted(set().union(*[set(v) for v in folds_used.values()]))
    with C.timed(f"stage3/assemble/{mod}/tab_hgb (folds {tab_folds})"):
        p_tab, tab_rep = tab_baseline(mod, df, tab_folds)
    # ---- embeddings: concat aligned arch blocks -> PCA fit on OOF train-GT rows
    from sklearn.decomposition import PCA
    Fcat = np.concatenate([per_arch[a]["F"] for a in per_arch], axis=1).astype(np.float64)
    ok = np.isfinite(Fcat).all(axis=1)
    fit = ok & (df["split"] == "train").to_numpy() & (df["source"] == "gt").to_numpy()
    dim = int(S.s3()["pca_dim"])
    k = int(min(dim, fit.sum(), Fcat.shape[1]))
    E = np.full((n, dim), np.nan, np.float32)
    pca_info = {"fit_rows": int(fit.sum()), "dim": k}
    if k >= 1:
        pca = PCA(n_components=k, random_state=S.seed()).fit(Fcat[fit])
        E[ok, :k] = pca.transform(Fcat[ok]).astype(np.float32)
        if k < dim:
            E[ok, k:] = 0.0
        pca_info["explained_var"] = float(pca.explained_variance_ratio_.sum())
        np.savez(S.PREDS / f"pca_{mod}.npz", mean=pca.mean_, components=pca.components_,
                 explained=pca.explained_variance_ratio_, archs=np.array(list(per_arch)))
    # ---- per-fold-model test embeddings (Stage 4 averages its PREDICTIONS over them instead of feeding the mean
    # embedding, which is shrunk by the imperfect cross-fold alignment: ~0.8x per-dimension std vs one fold model)
    emb_folds = {}
    if k >= 1:
        common_f = set.intersection(*[set(per_arch[a]["F_test_fold"]) for a in per_arch])
        for f in sorted(common_f):
            rows_f = [per_arch[a]["F_test_fold"][f][0] for a in per_arch]
            if any(not np.array_equal(rows_f[0], r) for r in rows_f[1:]):
                raise RuntimeError(f"{mod} fold{f}: test rows differ between architectures")
            Xf = np.concatenate([per_arch[a]["F_test_fold"][f][1] for a in per_arch], axis=1).astype(np.float64)
            okf = np.isfinite(Xf).all(axis=1)
            Ef = np.zeros((len(Xf), dim), np.float32)
            Ef[okf, :k] = pca.transform(Xf[okf]).astype(np.float32)
            emb_folds[f] = (rows_f[0][okf], Ef[okf])
        if emb_folds:
            mean_e = np.zeros((n, dim))
            cnt_e = np.zeros(n)
            for f, (r_, e_) in emb_folds.items():
                mean_e[r_] += e_
                cnt_e[r_] += 1
            okm = (cnt_e > 0) & ok & (df["split"] == "test").to_numpy()
            pca_info["test_emb_mean_vs_folds_max_abs_diff"] = (
                float(np.abs(mean_e[okm] / cnt_e[okm][:, None] - E[okm]).max()) if okm.any() else None)
            sd_f = np.mean([e_.std(axis=0)[:k].mean() for _, e_ in emb_folds.values()])
            pca_info["test_emb_std_single_fold_vs_mean"] = [round(float(sd_f), 4),
                                                            round(float(E[okm, :k].std(axis=0).mean()), 4)
                                                            if okm.any() else None]
    # ---- output frame
    out = df[["key", "split", "mod", "stem", "source", "cand_id", "gt_idx"]].copy()
    for a in S.s3()["archs"]:
        out[f"p_anom_{a}"] = per_arch[a]["P"].astype(np.float32) if a in per_arch else np.float32(np.nan)
    out["p_anom"] = p_anom.astype(np.float32)
    out["cause_probs"] = [json.dumps({c: round(float(v), 6) for c, v in zip(cids, row)}) if np.isfinite(row).all()
                          else None for row in cp]
    for j in range(dim):
        out[f"emb_{j}"] = E[:, j]
    out["p_vis"] = p_vis.astype(np.float32)
    out["p_tab"] = p_tab["ctx+v2"].astype(np.float32)
    out["tv_mode"] = df["tv_mode"].to_numpy()
    out["tv_n_set"] = df["tv_n_set"].to_numpy(np.int64)
    for col in S.CTX_COLS[mod]:
        out[col] = df[col].to_numpy(np.float32)
    for col in S.FEAT_COLS[mod]:
        out[col] = df[col].to_numpy(np.float32)
    out["v2_score"] = (df["v2_score"].to_numpy(np.float32) if "v2_score" in df.columns
                       else np.zeros(n, np.float32))
    keep = np.isfinite(out["p_anom"].to_numpy())
    state = {"df": df, "per_arch": per_arch, "p_anom": p_anom, "cp": cp, "cids": cids, "align": align_info,
             "pca": pca_info, "folds_used": folds_used, "keep": keep, "p_vis": p_vis, "cpv": cpv, "p_tab": p_tab,
             "tab_rep": tab_rep, "emb_folds": emb_folds}
    return out[keep].reset_index(drop=True), state


def emb_fold_frame(mod: str, st: dict) -> pd.DataFrame:
    """Test rows x Stage-3 fold models: ids + s3_fold + emb_0..emb_{dim-1} (only rows kept in the main table)."""
    df, keep, dim = st["df"], st["keep"], int(S.s3()["pca_dim"])
    parts = []
    for f, (rows, E) in sorted(st["emb_folds"].items()):
        m = keep[rows]
        rows, E = rows[m], E[m]
        d = df.iloc[rows][["key", "split", "mod", "stem", "source", "cand_id", "gt_idx"]].reset_index(drop=True)
        d.insert(len(d.columns), "s3_fold", np.int64(f))
        parts.append(pd.concat([d, pd.DataFrame(E[:, :dim], columns=[f"emb_{j}" for j in range(dim)])], axis=1))
    if not parts:
        return pd.DataFrame(columns=["key", "split", "mod", "stem", "source", "cand_id", "gt_idx", "s3_fold"]
                            + [f"emb_{j}" for j in range(dim)])
    out = pd.concat(parts, ignore_index=True)
    out["cand_id"] = out["cand_id"].astype(np.int64)
    out["gt_idx"] = out["gt_idx"].astype(np.int64)
    return out


V2_OUT = S.ALL_FEAT_COLS + ["v2_score"]


def _sort_final(df: pd.DataFrame) -> pd.DataFrame:
    for c in S.ALL_CTX_COLS:
        if c not in df.columns:
            df[c] = np.float32(np.nan)
    for c in V2_OUT:                       # SCHEMAS.md: thermal_v2 columns are 0.0 for the other modality
        df[c] = (df[c].fillna(0.0) if c in df.columns else 0.0)
        df[c] = df[c].astype(np.float32)
    tail = S.ALL_CTX_COLS + V2_OUT
    base = [c for c in df.columns if c not in set(tail)]
    df = df[base + tail]
    df = df.sort_values(["mod", "key", "source", "gt_idx", "cand_id"]).reset_index(drop=True)
    df["cand_id"] = df["cand_id"].astype(np.int64)
    df["gt_idx"] = df["gt_idx"].astype(np.int64)
    return df


# ============================================================================ diagnostics
def _baseline_fp() -> dict:
    p = C.PLAN_MAIN / "diagnostics" / "official_baseline_train_audit.json"
    if not p.exists():
        return {}
    a = C.read_json(p)
    bg = a.get("anomaly_pred_analysis", {}).get("G05_G12", {}).get("by_group", {})
    out = {"crack": 0, "hotspot": 0}
    for g, d in bg.items():
        for cls in out:
            out[cls] += int(d.get(f"{cls}:total", 0)) - int(d.get(f"{cls}:match_iou>=0.5", 0))
    out["total_reported"] = a.get("anomaly_pred_analysis", {}).get("G05_G12", {}).get("n_false_positive")
    out["note"] = "official PRB detector, IN-SAMPLE (trained on these images) -> optimistic baseline"
    return out


def diagnostics(mod: str, st: dict, archs: list) -> dict:
    df, per_arch, p_anom, cp, cids = st["df"], st["per_arch"], st["p_anom"], st["cp"], st["cids"]
    tr = (df["split"] == "train").to_numpy() & np.isfinite(p_anom)      # predicted OOF rows only
    y = df["target"].to_numpy()
    src = df["source"].to_numpy()
    lab = (y >= 0) & tr
    gtm, cdm = lab & (src == "gt"), lab & (src == "cand")
    ci = {c: k for k, c in enumerate(cids)}
    cz = np.array([ci.get(c, -1) if isinstance(c, str) else -1 for c in df["cause"]])
    grp = df["group"].fillna("").to_numpy()
    rep = {"rows": {"oof_gt": int(gtm.sum()), "oof_cand": int(cdm.sum()), "oof_pos_gt": int((gtm & (y == 1)).sum()),
                    "oof_pos_cand": int((cdm & (y == 1)).sum()), "ambiguous_cand": int((tr & (y < 0)).sum()),
                    "test_cand": int(((df["split"] == "test").to_numpy() & np.isfinite(p_anom)).sum())},
           "folds_used": st["folds_used"], "alignment": st["align"], "pca": st["pca"]}

    def bm(p, m):
        mm = m & np.isfinite(p)
        return S.bin_metrics(y[mm], p[mm])

    # ---- per model (arch x fold)
    pm = {}
    for a in per_arch:
        pm[a] = {}
        for f, io in per_arch[a]["P_fold"].items():
            m = np.zeros(len(df), bool)
            m[io] = True
            P = per_arch[a]["P"]
            am = m & gtm & (y == 1) & (cz >= 0)
            d = {"gt": bm(P, m & gtm), "cand": bm(P, m & cdm),
                 "cause_gt": S.cause_metrics(cz[am], per_arch[a]["CP"][am], cids)}
            dj = S.ckpt_dir(mod, a, f) / "DONE.json"
            if dj.exists():
                dd = C.read_json(dj)
                d["train"] = {"best_epoch": dd.get("best_epoch"), "selected_epoch": dd.get("selected_epoch"),
                              "ckpt_select": dd.get("ckpt_select", "best"),
                              "val_auprc_best_vs_selected": [dd.get("best_score"), dd.get("selected_score")],
                              "total_sec": dd.get("total_sec"),
                              "peak_gb": dd.get("peak_gb"), "grad_ckpt": dd.get("grad_ckpt"),
                              "sec_per_epoch": float(np.mean([h["train_sec"] + h["val_sec"] for h in dd["history"]]))}
            pm[a][str(f)] = d
    rep["per_model"] = pm
    # ---- pooled OOF per arch + ensemble, TTA gain
    pooled = {}
    for a in per_arch:
        P, P0 = per_arch[a]["P"], per_arch[a]["P0"]
        am = gtm & (y == 1) & (cz >= 0) & np.isfinite(P)
        pooled[a] = {"gt": bm(P, gtm), "cand": bm(P, cdm),
                     "cause_gt": S.cause_metrics(cz[am], per_arch[a]["CP"][am], cids),
                     "tta_gain_auprc": {s: _gain(bm(P, m)["auprc"], bm(P0, m)["auprc"])
                                        for s, m in (("gt", gtm), ("cand", cdm))}}
    am = gtm & (y == 1) & (cz >= 0) & np.isfinite(p_anom)
    pooled["ensemble"] = {"gt": bm(p_anom, gtm), "cand": bm(p_anom, cdm),
                          "cause_gt": S.cause_metrics(cz[am], cp[am], cids)}
    rep["pooled"] = pooled
    rep["ensemble_gain_auprc"] = {}
    for s in ("gt", "cand"):
        e = pooled["ensemble"][s]["auprc"]
        singles = [pooled[a][s]["auprc"] for a in per_arch if pooled[a][s]["auprc"] is not None]
        rep["ensemble_gain_auprc"][s] = {"ensemble": e, "best_single": max(singles) if singles else None,
                                         "gain_vs_best": _gain(e, max(singles)) if singles else None,
                                         "gain_vs_mean": _gain(e, float(np.mean(singles))) if singles else None}
    # ---- FPs at the best-F1 threshold in the normal groups G05..G12
    ref = cdm if pooled["ensemble"]["cand"]["thr"] is not None else gtm
    thr = pooled["ensemble"]["cand"]["thr"] if ref is cdm else pooled["ensemble"]["gt"]["thr"]
    ng = np.isin(grp, S.NORMAL_GROUPS) & tr
    fp = {}
    if thr is not None:
        hit = np.isfinite(p_anom) & (p_anom >= thr)
        fp = {"threshold": thr, "threshold_from": "cand" if ref is cdm else "gt",
              "cand_fp": int((ng & (src == "cand") & (y == 0) & hit).sum()),
              "cand_ambiguous_hit": int((ng & (src == "cand") & (y < 0) & hit).sum()),
              "cand_tp": int((ng & (src == "cand") & (y == 1) & hit).sum()),
              "gt_normal_fp": int((ng & (src == "gt") & (y == 0) & hit).sum()),
              "gt_normal_rows": int((ng & (src == "gt") & (y == 0)).sum()),
              "by_group_cand_fp": {g: int(((grp == g) & (src == "cand") & (y == 0) & hit).sum())
                                   for g in S.NORMAL_GROUPS},
              "per_cause_recall_gt": {c: (float(hit[gtm & (cz == k)].mean()) if (gtm & (cz == k)).any() else None)
                                      for c, k in ci.items()},
              "per_cause_recall_cand": {c: (float(hit[cdm & (y == 1) & (cz == k)].mean())
                                            if (cdm & (y == 1) & (cz == k)).any() else None)
                                        for c, k in ci.items()}}
    bl = _baseline_fp()
    fp["official_baseline_fp_in_sample"] = bl.get(C.ANOM[mod])
    rep["fp_normal_groups_at_best_f1"] = fp
    # ---- detector confidence vs classifier on candidates
    dv = {}
    if cdm.any():
        f = {c: df[c].fillna(0).to_numpy(np.float64) for c in ("f_max_anom", "f_anom_seg", "f_anom_obb")
             if c in df.columns}
        if "f_anom_seg" in f and "f_anom_obb" in f:
            f["f_anom_mean"] = 0.5 * (f["f_anom_seg"] + f["f_anom_obb"])
        for k_, v in f.items():
            dv[k_] = bm(v, cdm)["auprc"]
        for a in per_arch:
            dv[f"p_anom_{a}"] = bm(per_arch[a]["P"], cdm)["auprc"]
        dv["p_anom"] = bm(p_anom, cdm)["auprc"]
        if "f_anom_mean" in f:
            dv["fused_mean(p_anom,f_anom_mean)"] = bm(0.5 * (p_anom + f["f_anom_mean"]), cdm)["auprc"]
            from scipy.stats import rankdata
            m = cdm & np.isfinite(p_anom)
            r = np.full(len(df), np.nan)
            r[m] = 0.5 * (rankdata(p_anom[m]) + rankdata(f["f_anom_mean"][m])) / m.sum()
            dv["fused_rank(p_anom,f_anom_mean)"] = bm(r, m)["auprc"]
        dv["note"] = ("smoke: fake candidates with synthetic detector confidences" if C.SMOKE
                      else "Stage-2 OOF candidates")
    rep["detector_vs_classifier_auprc_cand"] = dv
    rep["fusion_ablation"] = fusion_ablation(st, gtm, cdm, y, cz, cids, bm)
    rep["tab_hgb"] = st["tab_rep"]
    rep["v2_signal"] = v2_signal(mod, df, p_anom, gtm, cdm, y, cz, ci, grp)
    rep["v2_tables"] = {}
    for name in INFER_SETS + [x for x in S.sets_for(mod) if x not in INFER_SETS]:
        pth = S.crop_paths(name, mod)["v2meta"]
        if pth.exists():
            m = C.read_json(pth)
            rep["v2_tables"][name] = {k: m.get(k) for k in ("n", "n_images", "sec", "cpu_sec", "tv_mode", "base_kind",
                                                            "base_eligibility", "n_set_median")}
    return rep


def _m(d: dict) -> dict:
    return {k: d.get(k) for k in ("auprc", "auroc", "best_f1", "n", "n_pos")}


def fusion_ablation(st: dict, gtm, cdm, y, cz, cids, bm) -> dict:
    """Tabular-only (HGB) vs visual-only (fused network with the null tabular embedding) vs fused, on the same OOF
    rows; cause head fused vs visual-only on GT anomalies."""
    per_arch, p_anom, p_vis, p_tab = st["per_arch"], st["p_anom"], st["p_vis"], st["p_tab"]
    ok = np.isfinite(p_anom)
    out = {"note": "visual_only = same networks, tabular embedding replaced by the learned null embedding "
                   "(trained with tab_drop); tab_nn = the networks' auxiliary tab-only head; tab_hgb = "
                   "HistGradientBoosting on the tabular columns only (same folds)"}
    for s_, m in (("gt", gtm & ok), ("cand", cdm & ok)):
        d = {f"tab_hgb[{v}]": _m(bm(p_tab[v], m)) for v in p_tab}
        for a in per_arch:
            d[f"tab_nn[{a}]"] = _m(bm(per_arch[a]["Pt"], m))
            d[f"visual_only[{a}]"] = _m(bm(per_arch[a]["Pv"], m))
            d[f"fused[{a}]"] = _m(bm(per_arch[a]["P"], m))
        d["visual_only[ensemble]"] = _m(bm(p_vis, m))
        d["fused[ensemble]"] = _m(bm(p_anom, m))
        f_, v_ = d["fused[ensemble]"]["auprc"], d["visual_only[ensemble]"]["auprc"]
        t_ = d["tab_hgb[ctx+v2]"]["auprc"]
        d["gain_fused_vs_visual"] = _gain(f_, v_)
        d["gain_fused_vs_tab"] = _gain(f_, t_)
        out[s_] = d
    am = gtm & ok & (y == 1) & (cz >= 0)
    cause = {}
    for a in per_arch:
        cause[a] = {"fused": S.cause_metrics(cz[am], per_arch[a]["CP"][am], cids),
                    "visual_only": S.cause_metrics(cz[am], per_arch[a]["CPv"][am], cids)}
    amv = am & np.isfinite(st["cpv"]).all(axis=1)
    cause["ensemble"] = {"fused": S.cause_metrics(cz[amv], st["cp"][amv], cids),
                         "visual_only": S.cause_metrics(cz[amv], st["cpv"][amv], cids)}
    out["cause_gt"] = cause
    return out


def _auroc(y, s) -> float | None:
    from sklearn.metrics import roc_auc_score
    m = np.isfinite(s)
    yy = np.asarray(y)[m]
    if len(yy) == 0 or yy.min() == yy.max():
        return None
    return float(roc_auc_score(yy, np.asarray(s)[m]))


def _topk_hits(df: pd.DataFrame, rows: np.ndarray, score: np.ndarray, y: np.ndarray, cz: np.ndarray) -> dict:
    """Exact within-image top-k: in every image with k >= 1 labelled anomaly candidates, are they the k highest
    scores among its labelled candidates?  -> hit rate over anomalies, overall and per cause index."""
    keys = df["key"].to_numpy()
    hit = np.zeros(len(df), bool)
    for _, ii in pd.Series(np.nonzero(rows)[0]).groupby(keys[rows]):
        ii = ii.to_numpy()
        k = int((y[ii] == 1).sum())
        if k == 0:
            continue
        top = ii[np.argsort(-score[ii], kind="stable")[:k]]
        hit[top] = True
    pos = rows & (y == 1)
    out = {"n_anom": int(pos.sum()), "hit_rate": float(hit[pos].mean()) if pos.any() else None, "by_cause": {}}
    for c in sorted(set(cz[pos].tolist())):
        m = pos & (cz == c)
        out["by_cause"][int(c)] = {"n": int(m.sum()), "hit_rate": float(hit[m].mean())}
    return out


def v2_signal(mod: str, df: pd.DataFrame, p_anom, gtm, cdm, y, cz, ci: dict, grp) -> dict:
    """thermal_v2 evidence on the OOF rows: single-feature AUROCs (GT / candidate rows), IR v2_score AUROC / AUPRC
    (all, per group), exact within-image top-k per cause (v2_score vs fused p_anom)."""
    ok = np.isfinite(p_anom)
    out = {"feature_auroc": {c: {"gt": _auroc(y[gtm & ok], df[c].to_numpy(np.float64)[gtm & ok]),
                                 "cand": _auroc(y[cdm & ok], df[c].to_numpy(np.float64)[cdm & ok])}
                             for c in S.FEAT_COLS[mod]}}
    if mod != "IR" or "v2_score" not in df.columns:
        return out
    v = df["v2_score"].to_numpy(np.float64)
    inv = {k: c for c, k in ci.items()}
    vs = {"cand": _m(S.bin_metrics(y[cdm & ok], v[cdm & ok])), "gt": _m(S.bin_metrics(y[gtm & ok], v[gtm & ok]))}
    vs["by_group_cand_auroc"] = {g: _auroc(y[cdm & ok & (grp == g)], v[cdm & ok & (grp == g)])
                                 for g in sorted(set(grp[cdm & ok].tolist())) if g}
    tk = {}
    for name, sc in (("v2_score", v), ("p_anom", np.asarray(p_anom, np.float64))):
        r = _topk_hits(df, cdm & ok, sc, y, cz)
        r["by_cause"] = {inv.get(k, str(k)): d for k, d in r["by_cause"].items()}
        tk[name] = r
    vs["exact_topk_cand"] = tk
    by_mode = {}
    for md in sorted(set(df.loc[cdm & ok, "tv_mode"].astype(str))):
        m = cdm & ok & (df["tv_mode"].astype(str).to_numpy() == md)
        by_mode[md] = {"n": int(m.sum()), "auroc": _auroc(y[m], v[m])}
    vs["by_tv_mode_cand_auroc"] = by_mode
    out["v2_score"] = vs
    return out


def _gain(a, b):
    return None if a is None or b is None else float(a - b)


def step_assemble(args):
    outs_oof, outs_test, outs_emb, rep = [], [], [], {"smoke": C.SMOKE, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                        "tta": S.s3()["tta"], "archs": args.archs}
    complete = True
    from threadpoolctl import threadpool_limits
    for mod in args.mods:
        # small dense linear algebra (Procrustes SVDs, PCA): uncapped OpenBLAS threads spin against the other
        # stages' CPU load (measured 1.8 s per 512x512 SVD at load 27 vs ~0.05 s capped)
        with C.timed(f"stage3/assemble/{mod}"), threadpool_limits(limits=4):
            out, st = assemble_mod(mod, args.archs, args.allow_partial)
        if out is None:
            print(f"[assemble {mod}] no predictions")
            complete = False
            continue
        complete &= all(len(v) == C.N_FOLDS for v in st["folds_used"].values()) and \
            set(st["folds_used"]) == set(S.s3()["archs"])
        outs_oof.append(out[out["split"] == "train"])
        outs_test.append(out[out["split"] == "test"])
        outs_emb.append(emb_fold_frame(mod, st))
        rep[mod] = diagnostics(mod, st, args.archs)
    if not outs_oof:
        raise RuntimeError("nothing to assemble")
    oof, test = _sort_final(pd.concat(outs_oof, ignore_index=True)), _sort_final(pd.concat(outs_test, ignore_index=True))
    emb = pd.concat(outs_emb, ignore_index=True).sort_values(["mod", "key", "source", "gt_idx", "cand_id", "s3_fold"])
    emb = emb.reset_index(drop=True)
    C.save_df(oof, S.OUT_OOF)
    C.save_df(test, S.OUT_TEST)
    C.save_df(emb, S.OUT_TEST_EMB)
    rep["outputs"] = {"oof": str(S.OUT_OOF), "oof_rows": len(oof), "test": str(S.OUT_TEST), "test_rows": len(test),
                      "test_emb_folds": str(S.OUT_TEST_EMB), "test_emb_fold_rows": len(emb),
                      "columns": list(oof.columns)}
    C.write_json(S.REPORT, rep)
    print(f"[assemble] {len(oof)} OOF rows -> {S.OUT_OOF}\n           {len(test)} test rows -> {S.OUT_TEST}\n"
          f"           report -> {S.REPORT}")
    for mod in args.mods:
        if mod in rep:
            e = rep[mod]["pooled"]["ensemble"]
            print(f"  {mod}: ensemble AUPRC gt {e['gt']['auprc']} cand {e['cand']['auprc']} | cause acc "
                  f"{e['cause_gt']['acc']} mF1 {e['cause_gt']['macro_f1']} | FP@bestF1 G05-12 "
                  f"{rep[mod]['fp_normal_groups_at_best_f1'].get('cand_fp')} (baseline "
                  f"{rep[mod]['fp_normal_groups_at_best_f1'].get('official_baseline_fp_in_sample')})")
            fa = rep[mod]["fusion_ablation"]
            for s_ in ("gt", "cand"):
                d = fa[s_]
                print(f"     {s_:4s} AUPRC tab_hgb {d['tab_hgb[ctx+v2]']['auprc']} (ctx {d['tab_hgb[ctx]']['auprc']}, "
                      f"v2 {d['tab_hgb[v2]']['auprc']}) | visual-only {d['visual_only[ensemble]']['auprc']} | "
                      f"fused {d['fused[ensemble]']['auprc']}")
            vs = rep[mod]["v2_signal"].get("v2_score")
            if vs:
                print(f"     v2_score AUROC cand {vs['cand']['auroc']} gt {vs['gt']['auroc']} | exact top-k cand "
                      f"v2 {vs['exact_topk_cand']['v2_score']['hit_rate']} p_anom "
                      f"{vs['exact_topk_cand']['p_anom']['hit_rate']}")
    if complete and not C.SMOKE and set(args.mods) == set(C.MODS):
        C.mark_done(S.STAGE, {"oof_rows": len(oof), "test_rows": len(test),
                              **{m: {"auprc_gt": rep[m]["pooled"]["ensemble"]["gt"]["auprc"],
                                     "auprc_cand": rep[m]["pooled"]["ensemble"]["cand"]["auprc"]} for m in C.MODS}})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", default="predict,assemble")
    ap.add_argument("--mods", default="EO,IR")
    ap.add_argument("--archs", default=None)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--parts", default=",".join(PARTS))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--allow-partial", action="store_true", help="assemble with missing fold models (no DONE flag)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--lock", default=None, help="flock path acquired per model during predict")
    args = ap.parse_args()
    args.mods = [m.strip().upper() for m in args.mods.split(",") if m.strip()]
    args.archs = [a.strip() for a in (args.archs or ",".join(S.s3()["archs"])).split(",") if a.strip()]
    args.folds = [int(f) for f in args.folds.split(",") if f.strip()]
    args.parts = [p.strip() for p in args.parts.split(",") if p.strip()]
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    if "predict" in steps:
        step_predict(args)
    if "assemble" in steps:
        step_assemble(args)


if __name__ == "__main__":
    main()
