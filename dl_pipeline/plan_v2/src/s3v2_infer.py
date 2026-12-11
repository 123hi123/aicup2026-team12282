# -*- coding: utf-8 -*-
"""Stage 3c v3 (contract: SCHEMAS_V2.md sections 7.4 / 7.5, WP-E): IR classifier inference, assembly with the
inherited EO rows, per-domain Platt calibration, ablation report.

    flock /tmp/aicup_gpu.lock env AICUP_GPU_LOCK_HELD=1 python src/s3v2_infer.py --steps predict --folds 0
    python src/s3v2_infer.py --steps assemble,ablation                    # CPU

predict   (GPU) per trained (arch, fold k) model, TTA stage3.tta ->
          SCRATCH/stage3_preds/IR_{arch}_fold{k}_{part}.npz (v1 keys: set, row, p, p_views, cause, feat, tta, p_vis,
          cause_vis, p_tabnn). Parts: oof = fold-val rows of gt + oof; oofagc = fold-val rows of gtagc + oofagc;
          test = every test row; anchor = fixed train-GT subset used to align the fold feature spaces.
assemble  (CPU) p_anom = mean of the archs (each: TTA mean); p_vis = the same networks with the null tabular
          embedding; p_tab = per-fold HistGradientBoosting on TAB_COLS_V3 (fold-train rows of the four train sets +
          the fold's pseudo-label rows); embeddings = v1 generalised Procrustes over the fold models + PCA-32 fitted
          on the train `gt` rows (CKPT/cls_ir_v3/pca_IR.npz). Test rows = mean over the fold models, except rows of
          pseudo-labelled test images when stage2.pseudo.heldout_scoring: the fold model pl_fold(stem) only
          (pl_heldout = True) - the other fold models were trained on that image's pseudo-labels.
          Calibration (stage3.calibrate = platt): sigmoid(a * logit(p) + b) per score and IR domain, fitted on OOF
          candidate rows (target 0 / 1), cross-fitted over the strict folds for OOF rows, fitted on all OOF rows for
          test rows. IR_pseudo fit set = agc-view rows of array images (n_modules >= stage5.pseudo_min_modules)
          unless they hold fewer than stage3.calib_min_pos positives (then all agc rows) -> calib_IR.json.
          EO rows are copied from inherited/v1_eo_cls_ckpts (view 'orig', domain 'EO', p_*_cal = raw,
          oof_leaky_v1 on the train rows). Writes oof/crop_cls_probs.parquet, test_preds/crop_cls_probs.parquet,
          test_preds/crop_cls_emb_folds.parquet, diagnostics/stage3_v2_report.json. An assembly whose inputs
          (prediction files, checkpoints, crop builds, folds, inherited EO tables, config) are unchanged is not
          redone: the tables keep their mtime, which Stage 4 / 5 use as their staleness key (--force overrides).
ablation  (CPU) diagnostics/stage3_v2_ablation.json; writes logs/STAGE_3.DONE when every arch x fold of a full
          (non-smoke) run is assembled.
"""
from __future__ import annotations

import v2common as V  # noqa: F401  (first project import: rule R2)

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

import s3v2_common as SC
import stage3_infer as I1  # v1: gpa, _map

# v1 stage3_infer puts plan_v1/src at the FRONT of sys.path when imported; v2 modules must keep precedence (R2 / R3)
_v1 = str(V.V1_SRC)
while _v1 in sys.path:
    sys.path.remove(_v1)
sys.path.append(_v1)

C = V.C
PARTS = ("oof", "oofagc", "test", "anchor")
ID_COLS = ["key", "split", "mod", "stem", "source", "view", "domain", "cand_id", "gt_idx"]
P_COLS = ("p_anom", "p_vis", "p_tab")
EO_FEATS = ["eo_rel_L", "eo_rel_L_z", "eo_rel_contrast", "eo_highlight_frac"]
TAB_VARIANTS = {"all": SC.TAB_COLS_V3, "v3": SC.FEAT_COLS_V3, "ctx": SC.CTX_COLS_V3}
IR_DOMAINS = ("IR_gray", "IR_pseudo")
DOMAIN_VIEW = {"IR_gray": "orig", "IR_pseudo": "agc"}   # the train view that stands for the domain
PART_SETS = {"oof": ("gt", "oof"), "oofagc": ("gtagc", "oofagc"), "test": ("test",), "anchor": ("gt",)}
ASSEMBLE_VERSION = 1                                    # bump when the assembly logic changes its outputs


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def emb_dim() -> int:
    return int(SC.s3()["emb_dim"])


# ============================================================================ row selection
def anchor_rows(df: pd.DataFrame) -> np.ndarray:
    """Fixed train-GT subset (orig view): every anomaly + anchor_normals normals, identical for every model."""
    base = (df["set"] == "gt").to_numpy()
    t = df["target"].to_numpy()
    pos, neg = np.nonzero(base & (t == 1))[0], np.nonzero(base & (t == 0))[0]
    rng = np.random.default_rng(SC.seed() + 77)
    k = min(len(neg), int(SC.s3()["anchor_normals"]))
    return np.sort(np.concatenate([pos, rng.choice(neg, k, replace=False)]) if k else pos)


def part_rows(df: pd.DataFrame, part: str, fold: int) -> np.ndarray:
    if part == "anchor":
        return anchor_rows(df)
    if part == "test":
        return np.nonzero((df["set"] == "test").to_numpy())[0]
    if part not in ("oof", "oofagc"):
        raise ValueError(f"part must be one of {PARTS}, got {part!r}")
    sets = ("gt", "oof") if part == "oof" else ("gtagc", "oofagc")
    val = set(V.fold_lists(fold)[1])
    return np.nonzero((df["set"].isin(sets) & df["stem"].isin(val)).to_numpy())[0]


def _model_time(arch: str, fold: int) -> str:
    return str(V.read_json(SC.ckpt_dir(arch, fold) / "DONE.json").get("time"))


def part_sig(part: str, sig: dict | None = None) -> str:
    """Build identity (crop time, rows, v3-table time) of the crop sets a prediction part reads. A crop set that
    was rebuilt with the same number of rows (other consensus geometry, other pseudo-labels, other thermal_v3
    table) has the same `row` ids but other pixels / tabular inputs: its predictions are stale."""
    sig = SC.crop_sig() if sig is None else sig
    return SC.jdump({s: sig[s] for s in PART_SETS[part]})


def pred_ok(path, df: pd.DataFrame, rows: np.ndarray, model_time: str, crop_sig: str | None = None) -> bool:
    """An existing prediction file is reusable iff it covers exactly these rows (same crop sets, same order), was
    produced by the current checkpoint and (crop_sig given) on the current build of its crop sets."""
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            if "model_time" not in z.files or str(z["model_time"]) != model_time:
                return False
            if crop_sig is not None and ("crop_sig" not in z.files or str(z["crop_sig"]) != crop_sig):
                return False
            return (np.array_equal(z["row"], df["row"].to_numpy()[rows])
                    and np.array_equal(z["set"], df["set"].to_numpy()[rows].astype(str)))
    except (OSError, ValueError, KeyError) as e:
        log(f"   [predict] {path.name} unreadable ({e!r}) -> recompute")
        return False


# ============================================================================ predict (GPU)
def step_predict(args) -> None:
    V.require_gpu_lock()
    import torch
    import stage3_model as M
    import s3v2_train as T
    if not torch.cuda.is_available():
        raise RuntimeError("s3v2_infer.py --steps predict needs a CUDA device")
    torch.backends.cudnn.benchmark = True
    c = SC.s3()
    tta = tuple(c["tta"])
    df, paths = SC.load_tables(SC.SETS)
    arrays = T.table_arrays_v3(df, T.hotspot_causes())
    store = SC.CropStore(paths)
    SC.PREDS.mkdir(parents=True, exist_ok=True)
    csig = SC.crop_sig()
    psig = {p: part_sig(p, csig) for p in PARTS}
    nw = int(args.workers if args.workers is not None else c["workers"])
    for fold in args.folds:
        for arch in args.archs:
            if not SC.model_done(arch, fold):
                raise RuntimeError(f"[predict IR/{arch}/fold{fold}] no trained model in {SC.ckpt_dir(arch, fold)} - "
                                   f"run step S3_train_{arch}_f{fold} (python src/s3v2_train.py --folds {fold} "
                                   f"--archs {arch})")
            mt = _model_time(arch, fold)
            rows_of = {p: part_rows(df, p, fold) for p in args.parts}
            todo = [p for p in args.parts
                    if args.force or not pred_ok(SC.pred_path(arch, fold, p), df, rows_of[p], mt, psig[p])]
            if not todo:
                log(f"[predict IR/{arch}/fold{fold}] parts {list(args.parts)} up to date -> skip")
                continue
            with V.timed(f"stage3v2/predict/IR/{arch}/fold{fold}"):
                model, meta = M.load_checkpoint(SC.ckpt_dir(arch, fold) / "best.pt")
                if list(meta.get("tab_cols", [])) != list(SC.TAB_COLS_V3):
                    raise RuntimeError(f"{SC.ckpt_dir(arch, fold) / 'best.pt'} was trained on other tabular columns "
                                       f"than TAB_COLS_V3 - retrain with --force")
                A = T.arch_cfg(arch)
                ib = int(A.get("infer_batch", 2 * int(A["batch"])))
                for part in todo:
                    rows = rows_of[part]
                    t0 = time.time()
                    sp = M.PlanSampler()
                    sp.set_plan([(int(i), -1) for i in rows])
                    ld = T.make_loader_v3(T.CropDatasetV3(store, arrays, train=False), sp, ib, nw if len(rows) else 0,
                                          False)
                    out = M.predict(model, ld, tta=tta, want_feats=True)
                    del ld
                    if not np.array_equal(out["idx"], rows):
                        raise RuntimeError(f"[predict IR/{arch}/fold{fold}/{part}] prediction order mismatch")
                    dst = V.guard_write(SC.pred_path(arch, fold, part))
                    tmp = dst.with_name(dst.stem + ".tmp.npz")
                    np.savez(tmp, set=df["set"].to_numpy()[rows].astype(str), row=df["row"].to_numpy()[rows],
                             p=out["p"].astype(np.float32), p_views=out["p_views"].astype(np.float32),
                             cause=out["cause"].astype(np.float32), feat=out["feat"], tta=np.array(tta),
                             p_vis=out["p_vis"].astype(np.float32), cause_vis=out["cause_vis"].astype(np.float32),
                             p_tabnn=out["p_tabnn"].astype(np.float32), model_time=np.array(mt),
                             crop_sig=np.array(psig[part]))
                    os.replace(tmp, dst)
                    dt = time.time() - t0
                    log(f"   {part}: {len(rows)} rows x {len(tta)} views {dt:.0f}s "
                        f"({len(rows) * len(tta) / max(dt, 1e-6):.0f} crop-views/s)")
                del model
                torch.cuda.empty_cache()


# ============================================================================ calibration (pure, CPU)
_Z_MAX = float(np.log((1.0 - 1e-6) / 1e-6))      # calibrated probabilities stay inside [1e-6, 1 - 1e-6]


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def platt_fit(p, y) -> dict:
    """Logistic map sigmoid(a * logit(p) + b) fitted on (p, y in {0, 1}). Degenerate input (fewer than 2 rows of a
    class, non-finite or non-increasing fit) -> the identity map, with `status` saying why."""
    p, y = np.asarray(p, np.float64), np.asarray(y).astype(int)
    ok = np.isfinite(p)
    p, y = p[ok], y[ok]
    n, n_pos = int(len(y)), int(y.sum())
    par = {"a": 1.0, "b": 0.0, "n": n, "n_pos": n_pos, "status": "ok"}
    if n_pos < 2 or n - n_pos < 2:
        par["status"] = "identity: fewer than 2 rows of a class"
        return par
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=1.0e6, solver="lbfgs", max_iter=1000)
    lr.fit(_logit(p)[:, None], y)
    a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    if not (np.isfinite(a) and np.isfinite(b)) or a <= 0:
        par["status"] = f"identity: degenerate fit (a={a:.4g}, b={b:.4g})"
        return par
    par.update(a=a, b=b)
    return par


def platt_apply(p, par: dict) -> np.ndarray:
    """Calibrated probabilities; NaN inputs stay NaN."""
    p = np.asarray(p, np.float64)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    z = np.clip(float(par["a"]) * _logit(p[ok]) + float(par["b"]), -_Z_MAX, _Z_MAX)
    out[ok] = 1.0 / (1.0 + np.exp(-z))
    return out


def crossfit_index(fold: np.ndarray, fit_mask: np.ndarray, folds: list) -> dict:
    """{k: indices of the fit rows used for the rows of fold k} = fit rows of every OTHER fold (never fold k)."""
    fold = np.asarray(fold)
    fit_mask = np.asarray(fit_mask, bool)
    return {int(k): np.nonzero(fit_mask & (fold != int(k)) & np.isin(fold, list(folds)))[0] for k in folds}


def crossfit_platt(p, y, fold, fit_mask, folds: list) -> tuple:
    """-> (calibrated p for the rows whose fold is in `folds` (NaN elsewhere), {"folds": {k: par}, "all": par}).
    The map applied to a row of fold k is fitted on the fit rows of the other folds only."""
    p, y, fold = np.asarray(p, np.float64), np.asarray(y), np.asarray(fold)
    out = np.full(len(p), np.nan)
    pars = {}
    for k, idx in crossfit_index(fold, fit_mask, folds).items():
        par = platt_fit(p[idx], y[idx])
        pars[str(k)] = par
        m = fold == k
        out[m] = platt_apply(p[m], par)
    fit_all = np.asarray(fit_mask, bool) & np.isin(fold, list(folds))
    return out, {"folds": pars, "all": platt_fit(p[fit_all], y[fit_all])}


def pseudo_fit_mask(base: np.ndarray, y: np.ndarray, n_modules: np.ndarray, min_modules: int, min_pos: int) -> tuple:
    """IR_pseudo fit set: the agc candidate rows (`base`) of array images (n_modules >= min_modules) - every real
    pseudo-colour test image is an array - unless that subset holds fewer than min_pos positives: then all of
    `base`. -> (mask, "array" | "all")."""
    base = np.asarray(base, bool)
    arr = base & (np.asarray(n_modules) >= int(min_modules))
    if int((np.asarray(y)[arr] == 1).sum()) >= int(min_pos):
        return arr, "array"
    return base, "all"


def calibrate(df: pd.DataFrame, scores: dict, folds: list, cfg: dict | None = None) -> tuple:
    """Per-domain Platt calibration of the IR table. df: split, source, view, domain, target, fold, n_modules;
    scores: {col: array aligned with df}. -> ({col + "_cal": array}, calib json)."""
    c = cfg or SC.s3()
    method = str(c.get("calibrate", "platt")).lower()
    if method not in ("platt", "none"):
        raise ValueError(f"stage3.calibrate must be 'platt' or 'none', got {method!r}")
    min_mod = int(V.cfg()["stage5"]["pseudo_min_modules"])
    min_pos = int(c["calib_min_pos"])
    split, src, view = df["split"].to_numpy(), df["source"].to_numpy(), df["view"].to_numpy()
    dom, tgt = df["domain"].to_numpy(), df["target"].to_numpy(np.int64)
    fold, nmod = df["fold"].to_numpy(np.int64), df["n_modules"].to_numpy(np.int64)
    out = {f"{k}_cal": np.asarray(v, np.float64).copy() for k, v in scores.items()}
    info = {"method": method, "folds": [int(f) for f in folds], "pseudo_min_modules": min_mod,
            "calib_min_pos": min_pos, "time": SC.now()}
    if method == "none":
        return out, info
    valid = np.ones(len(df), bool)                       # rows that have every score (smoke: only the run's folds)
    for p in scores.values():
        valid &= np.isfinite(np.asarray(p, np.float64))
    for d in IR_DOMAINS:
        tr = (split == "train") & (view == DOMAIN_VIEW[d])
        te = (split == "test") & (dom == d)
        base = tr & (src == "cand") & ((tgt == 0) | (tgt == 1)) & valid & np.isin(fold, list(folds))
        fit, fit_set = (pseudo_fit_mask(base, tgt, nmod, min_mod, min_pos) if d == "IR_pseudo" else (base, "all"))
        info[d] = {"fit_set": fit_set, "n_fit": int(fit.sum()), "n_fit_pos": int((tgt[fit] == 1).sum()),
                   "n_cand_rows": int(base.sum()), "n_cand_pos": int((tgt[base] == 1).sum()),
                   "n_array_rows": int((base & (nmod >= min_mod)).sum()),
                   "n_array_pos": int((tgt[base & (nmod >= min_mod)] == 1).sum())}
        for col, p in scores.items():
            p = np.asarray(p, np.float64)
            cal, pars = crossfit_platt(p, tgt, np.where(tr, fold, -1), fit & np.isfinite(p), folds)
            out[f"{col}_cal"][tr] = cal[tr]
            out[f"{col}_cal"][te] = platt_apply(p[te], pars["all"])
            info[d][col] = pars
    return out, info


# ============================================================================ test aggregation (pure)
def test_weights(pl_fold: np.ndarray, heldout: np.ndarray, folds_avail: list) -> tuple:
    """Fold-model weights of the test rows -> (W (n, len(folds_avail)), used_heldout (n,) bool).
    Normal rows: every available fold model. Rows of pseudo-labelled images (`heldout`): only the model of
    pl_fold (the one that never saw the image's pseudo-labels); if that model is not available (smoke / partial
    run) the row falls back to the mean and is NOT flagged."""
    pl_fold = np.asarray(pl_fold, np.int64)
    heldout = np.asarray(heldout, bool)
    fa = np.asarray(list(folds_avail), np.int64)
    W = np.ones((len(pl_fold), len(fa)), np.float64)
    ho = heldout & np.isin(pl_fold, fa)
    W[ho] = (pl_fold[ho][:, None] == fa[None, :]).astype(np.float64)
    return W, ho


# ============================================================================ tabular baseline
def tab_baseline_v3(df: pd.DataFrame, folds: list, W: np.ndarray, test_idx: np.ndarray) -> tuple:
    """Tabular-only HistGradientBoosting, fold-honest: for each fold k fit on the fold-train rows of the four train
    sets (target 0 / 1; normals capped at tab_hgb.max_normals with inverse-rate weights) + the pseudo-label rows
    with pl_fold != k, predict the fold-val rows and every test row (combined with the weights W of test_weights).
    Variants: all (-> p_tab), v3 only, ctx only. -> ({variant: p aligned with df, NaN where not predicted}, report)"""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits
    c = SC.s3()
    hc = c["tab_hgb"]
    n = len(df)
    y = df["target"].to_numpy(np.int64)
    split, kind = df["split"].to_numpy(), df["pl_kind"].to_numpy()
    plf = df["pl_fold"].to_numpy(np.int64)
    crossfit = bool(V.cfg()["stage2"]["pseudo"].get("crossfit", True))
    is_pl = (split == "test") & (((kind == "pos") & (y == 1) & bool(c["pl"].get("use_pos", True)))
                                 | ((kind == "hardneg") & (y == 0) & bool(c["pl"].get("use_hardneg", True))))
    X = {v: df[cols].to_numpy(np.float32) for v, cols in TAB_VARIANTS.items()}
    out = {v: np.full(n, np.nan) for v in TAB_VARIANTS}
    tsum = {v: np.zeros(len(test_idx)) for v in TAB_VARIANTS}
    rep = {"params": dict(hc), "folds": {}}
    t0 = time.time()
    for ci, f in enumerate(folds):
        trs, vas = (set(x) for x in V.fold_lists(f))
        tr = ((split == "train") & df["stem"].isin(trs).to_numpy()) | (is_pl & ((plf != f) | (not crossfit)))
        tr &= (y == 0) | (y == 1)
        va = (split == "train") & df["stem"].isin(vas).to_numpy()
        pos, neg = np.nonzero(tr & (y == 1))[0], np.nonzero(tr & (y == 0))[0]
        if not len(pos) or not len(neg):
            if not V.SMOKE:
                raise RuntimeError(f"tab_hgb fold {f}: one-class training set ({len(pos)} pos, {len(neg)} neg)")
            prior = len(pos) / max(len(pos) + len(neg), 1)
            for v in TAB_VARIANTS:
                out[v][va] = prior
                tsum[v] += W[:, ci] * prior
            rep["folds"][str(f)] = f"one class ({len(pos)} pos, {len(neg)} neg) -> constant prior {prior:.4f}"
            continue
        rng = np.random.default_rng(SC.seed() + 500 + f)
        k = min(len(neg), int(hc["max_normals"]))
        negs = np.sort(rng.choice(neg, k, replace=False)) if k < len(neg) else neg
        rows = np.concatenate([pos, negs])
        w = np.concatenate([np.ones(len(pos)), np.full(len(negs), len(neg) / max(len(negs), 1))])
        for v in TAB_VARIANTS:
            clf = HistGradientBoostingClassifier(
                max_iter=int(hc["max_iter"]), learning_rate=float(hc["learning_rate"]),
                max_leaf_nodes=int(hc["max_leaf_nodes"]), min_samples_leaf=int(hc["min_samples_leaf"]),
                l2_regularization=float(hc["l2"]), early_stopping=False, random_state=SC.seed() + f)
            with threadpool_limits(limits=int(hc.get("threads", 8))):
                clf.fit(X[v][rows], y[rows], sample_weight=w)
                if va.any():
                    out[v][va] = clf.predict_proba(X[v][va])[:, 1]
                if len(test_idx):
                    tsum[v] += W[:, ci] * clf.predict_proba(X[v][test_idx])[:, 1]
        rep["folds"][str(f)] = {"train_pos": int(len(pos)), "train_neg": int(len(neg)), "neg_used": int(len(negs)),
                                "pl_rows": int((tr & is_pl).sum()), "oof_rows": int(va.sum()),
                                "test_rows": int(len(test_idx))}
    wsum = W.sum(axis=1)
    for v in TAB_VARIANTS:
        if len(test_idx):
            out[v][test_idx] = tsum[v] / np.maximum(wsum, 1e-12)
    rep["sec"] = round(time.time() - t0, 1)
    return out, rep


# ============================================================================ assemble (CPU)
def _load_pred(arch: str, fold: int, part: str):
    p = SC.pred_path(arch, fold, part)
    if not p.exists():
        return None
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def assemble_ir(archs: list, folds: list, allow_partial: bool) -> tuple:
    """-> (IR output frame of the rows that have a prediction, state dict)."""
    import reasonbank as R
    df, _ = SC.load_tables(SC.SETS)
    cids = R.clusters_for(SC.ANOM)
    n, K = len(df), len(cids)
    pos = {(s, int(r)): i for i, (s, r) in enumerate(zip(df["set"].to_numpy(), df["row"].to_numpy()))}

    def ix(z, what):
        try:
            return np.array([pos[(s, int(r))] for s, r in zip(z["set"], z["row"])], np.int64)
        except KeyError:
            raise RuntimeError(f"{what}: rows that are not in the current crop sets - the predictions are stale; "
                               f"re-run `python src/s3v2_infer.py --steps predict`") from None

    test_idx = np.nonzero((df["set"] == "test").to_numpy())[0]
    heldout_on = bool(V.cfg()["stage2"]["pseudo"].get("heldout_scoring", True))
    pl_img = df["pl_image"].fillna(False).to_numpy(bool)[test_idx] & heldout_on
    plf = df["pl_fold"].to_numpy(np.int64)[test_idx]
    per_arch, align_info, folds_used = {}, {}, {}
    psig = {p: part_sig(p) for p in PARTS}
    for arch in archs:
        avail = []
        for f in folds:
            z = {p: _load_pred(arch, f, p) for p in PARTS}
            miss = [p for p, v in z.items() if v is None]
            if miss:
                if not allow_partial:
                    raise RuntimeError(f"IR/{arch}/fold{f}: prediction parts {miss} missing in {SC.PREDS} - run step "
                                       f"S3_predict_f{f} (or pass --allow-partial)")
                log(f"[assemble] WARN IR/{arch}/fold{f}: parts {miss} missing -> fold skipped (--allow-partial)")
                continue
            mt = _model_time(arch, f) if SC.model_done(arch, f) else None
            stale = [p for p, v in z.items() if mt is not None and str(v.get("model_time")) != mt]
            if stale:
                raise RuntimeError(f"IR/{arch}/fold{f}: prediction parts {stale} were made with another checkpoint "
                                   f"than {SC.ckpt_dir(arch, f) / 'best.pt'} - re-run step S3_predict_f{f}")
            stale = [p for p, v in z.items() if str(v.get("crop_sig")) != psig[p]]
            if stale:
                raise RuntimeError(f"IR/{arch}/fold{f}: prediction parts {stale} were made on another build of the "
                                   f"crop sets (s3v2_crops.py rebuilt them since) - re-run `python src/s3v2_infer.py "
                                   f"--steps predict --folds {f}` under the GPU lock (driver: `run_v2.sh --only 3 "
                                   f"--force` re-runs the predict steps; finished models are kept)")
            avail.append((f, z))
        if not avail:
            continue
        fa = [f for f, _ in avail]
        W, ho = test_weights(plf, pl_img, fa)
        wsum = W.sum(axis=1)
        P, P0, Pv, Pt = (np.full(n, np.nan) for _ in range(4))
        CP = np.full((n, K), np.nan)
        P_fold, anchor, feats_oof, feats_test = {}, {}, {}, {}
        nt = len(test_idx)
        pt, pvt, ptt, ct = np.zeros(nt), np.zeros(nt), np.zeros(nt), np.zeros((nt, K))
        for ci, (f, z) in enumerate(avail):
            io_parts = []
            for part in ("oof", "oofagc"):
                zo = z[part]
                io = ix(zo, f"IR/{arch}/fold{f}/{part}")
                P[io], P0[io], CP[io] = zo["p"], zo["p_views"][:, 0], zo["cause"]
                Pv[io], Pt[io] = zo["p_vis"], zo["p_tabnn"]
                io_parts.append((io, zo["feat"]))
            io_all = np.concatenate([a for a, _ in io_parts])
            P_fold[f] = io_all
            feats_oof[f] = (io_all, np.concatenate([b for _, b in io_parts]))
            zt = z["test"]
            it = ix(zt, f"IR/{arch}/fold{f}/test")
            if not np.array_equal(it, test_idx):
                raise RuntimeError(f"IR/{arch}/fold{f}/test does not cover the test crop set in order - re-run "
                                   f"`python src/s3v2_infer.py --steps predict --parts test --folds {f} --force`")
            w = W[:, ci]
            pt += w * zt["p"]
            pvt += w * zt["p_vis"]
            ptt += w * zt["p_tabnn"]
            ct += w[:, None] * zt["cause"]
            feats_test[f] = zt["feat"]
            anchor[f] = (ix(z["anchor"], f"IR/{arch}/fold{f}/anchor"), z["anchor"]["feat"])
        if nt:
            P[test_idx], Pv[test_idx], Pt[test_idx] = pt / wsum, pvt / wsum, ptt / wsum
            P0[test_idx] = P[test_idx]
            CP[test_idx] = ct / wsum[:, None]
        a_rows = [anchor[f][0] for f in fa]
        if any(not np.array_equal(a_rows[0], r) for r in a_rows[1:]):
            raise RuntimeError(f"IR/{arch}: anchor rows differ between fold models - re-run predict --parts anchor")
        if len(a_rows[0]) < 8:
            raise RuntimeError(f"IR/{arch}: only {len(a_rows[0])} anchor rows - cannot align the fold feature spaces")
        par, resid = I1.gpa({f: anchor[f][1] for f in fa})
        d = anchor[fa[0]][1].shape[1]
        Fm = np.full((n, d), np.nan, np.float32)
        for f, (io, fe) in feats_oof.items():
            Fm[io] = I1._map(par[f], fe)
        acc = np.zeros((nt, d))
        Ft = {}
        for ci, f in enumerate(fa):
            mf = I1._map(par[f], feats_test[f])
            Ft[f] = mf.astype(np.float32)
            acc += W[:, ci][:, None] * mf
        if nt:
            Fm[test_idx] = (acc / wsum[:, None]).astype(np.float32)
        per_arch[arch] = {"P": P, "P0": P0, "CP": CP, "Pv": Pv, "Pt": Pt, "F": Fm, "P_fold": P_fold, "F_test": Ft,
                          "heldout": ho}
        folds_used[arch] = fa
        align_info[arch] = {"folds": fa, "residual": {str(k): v for k, v in resid.items()},
                            "n_anchor": int(len(a_rows[0]))}
    if not per_arch:
        raise RuntimeError(f"nothing to assemble: no predictions for archs {archs} folds {folds} in {SC.PREDS}")
    fsets = {tuple(v) for v in folds_used.values()}
    if len(fsets) != 1:
        raise RuntimeError(f"the archs were predicted on different fold sets {folds_used} - cannot ensemble")
    fa = list(fsets.pop())
    W, ho = test_weights(plf, pl_img, fa)
    # ---- ensemble over archs
    Ps = np.stack([per_arch[a]["P"] for a in per_arch], 1)
    have = np.isfinite(Ps).all(axis=1)
    p_anom = np.where(have, Ps.mean(axis=1), np.nan)
    p_vis = np.where(have, np.stack([per_arch[a]["Pv"] for a in per_arch], 1).mean(axis=1), np.nan)
    cp = np.stack([per_arch[a]["CP"] for a in per_arch], 0).mean(axis=0)
    cp = cp / np.maximum(cp.sum(axis=1, keepdims=True), 1e-12)
    # ---- tabular baseline
    with V.timed(f"stage3v2/assemble/tab_hgb (folds {fa})"):
        p_tab, tab_rep = tab_baseline_v3(df, fa, W, test_idx)
    # ---- embeddings: concat aligned arch blocks -> PCA fitted on the train `gt` rows
    from sklearn.decomposition import PCA
    dim = emb_dim()
    Fcat = np.concatenate([per_arch[a]["F"] for a in per_arch], axis=1)
    ok = np.isfinite(Fcat).all(axis=1)
    fit = ok & (df["set"] == "gt").to_numpy()
    k = int(min(dim, fit.sum(), Fcat.shape[1]))
    if k < 1:
        raise RuntimeError("no predicted train `gt` row to fit the embedding PCA on")
    pca = PCA(n_components=k, random_state=SC.seed()).fit(Fcat[fit].astype(np.float64))
    E = np.full((n, dim), np.nan, np.float32)
    E[ok] = 0.0
    for s in range(0, n, 20000):
        m = np.nonzero(ok[s:s + 20000])[0] + s
        if len(m):
            E[m, :k] = pca.transform(Fcat[m].astype(np.float64)).astype(np.float32)
    SC.CKPT_ROOT.mkdir(parents=True, exist_ok=True)
    tmp = V.guard_write(SC.PCA_PATH.with_name("pca_IR.tmp.npz"))
    np.savez(tmp, mean=pca.mean_, components=pca.components_, explained=pca.explained_variance_ratio_,
             archs=np.array(list(per_arch)), folds=np.array(fa))
    os.replace(tmp, SC.PCA_PATH)
    pca_info = {"fit_rows": int(fit.sum()), "dim": k, "explained_var": float(pca.explained_variance_ratio_.sum())}
    emb_folds = {}
    for f in fa:
        Xf = np.concatenate([per_arch[a]["F_test"][f] for a in per_arch], axis=1).astype(np.float64)
        Ef = np.zeros((len(Xf), dim), np.float32)
        if len(Xf):
            Ef[:, :k] = pca.transform(Xf).astype(np.float32)
        emb_folds[f] = Ef
    del Fcat
    # ---- calibration
    keep = np.isfinite(p_anom)
    scores = {"p_anom": p_anom, "p_vis": p_vis, "p_tab": p_tab["all"]}
    cal, calib = calibrate(df, scores, fa)
    calib["archs"] = list(per_arch)
    V.write_json(SC.CALIB_PATH, calib)
    # ---- output frame
    out = df[["key", "split", "stem", "source", "view", "domain", "cand_id", "gt_idx"]].copy()
    out.insert(2, "mod", "IR")
    for a in SC.s3()["archs"]:
        out[f"p_anom_{a}"] = per_arch[a]["P"].astype(np.float32) if a in per_arch else np.float32(np.nan)
    out["p_anom"] = p_anom.astype(np.float32)
    out["p_vis"] = p_vis.astype(np.float32)
    out["p_tab"] = p_tab["all"].astype(np.float32)
    for col in P_COLS:
        out[f"{col}_cal"] = cal[f"{col}_cal"].astype(np.float32)
    out["cause_probs"] = [json.dumps({c: round(float(v), 6) for c, v in zip(cids, row)}, ensure_ascii=False)
                          if np.isfinite(row).all() else None for row in cp]
    out = pd.concat([out, pd.DataFrame(E, columns=[f"emb_{j}" for j in range(dim)], index=out.index)], axis=1)
    out["tv_mode"] = df["tv_mode"].to_numpy()
    out["tv_n_set"] = df["tv_n_set"].to_numpy(np.int64)
    out["n_modules"] = df["n_modules"].to_numpy(np.int64)
    feat = {c: df[c].to_numpy(np.float32) for c in SC.CTX_COLS_V3 + SC.V3_TABLE_COLS}
    out = pd.concat([out, pd.DataFrame(feat, index=out.index)], axis=1)
    hflag = np.zeros(n, bool)
    hflag[test_idx] = ho
    out["pl_heldout"] = hflag
    state = {"df": df, "keep": keep, "per_arch": per_arch, "p_anom": p_anom, "p_vis": p_vis, "p_tab": p_tab,
             "cal": cal, "calib": calib, "cids": cids, "align": align_info, "pca": pca_info, "folds": fa,
             "tab_rep": tab_rep, "emb_folds": emb_folds, "test_idx": test_idx, "heldout": hflag}
    return out[keep].reset_index(drop=True), state


def emb_fold_frame_ir(st: dict) -> pd.DataFrame:
    """IR test rows x fold models: ids + s3_fold + emb_* (only rows kept in the main table)."""
    df, keep, ti, dim = st["df"], st["keep"], st["test_idx"], emb_dim()
    cols = ["key", "split", "mod", "stem", "source", "cand_id", "gt_idx", "view", "domain", "s3_fold"]
    ecols = [f"emb_{j}" for j in range(dim)]
    parts = []
    m = keep[ti]
    base = df.iloc[ti[m]][["key", "split", "stem", "source", "cand_id", "gt_idx", "view", "domain"]].reset_index(drop=True)
    base.insert(2, "mod", "IR")
    for f, E in sorted(st["emb_folds"].items()):
        d = base.copy()
        d["s3_fold"] = np.int64(f)
        parts.append(pd.concat([d[cols], pd.DataFrame(E[m], columns=ecols)], axis=1))
    if not parts:
        return pd.DataFrame(columns=cols + ecols)
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------- inherited EO rows
def eo_ctx_cols() -> list:
    return list(SC.S1.CTX_COLS["EO"])


def eo_v1_rows(which: str) -> pd.DataFrame:
    name = "oof_crop_cls_probs.parquet" if which == "oof" else "test_crop_cls_probs.parquet"
    df = V.load_df(V.inh(f"v1_eo_cls_ckpts/{name}"))
    return df[df["mod"] == "EO"].reset_index(drop=True)


def smoke_eo_keys(which: str):
    """SMOKE only: the EO keys of the run's candidates table (the inherited EO rows are cut to them so that every
    classifier row has a candidate); None = keep everything."""
    if not V.SMOKE:
        return None
    p = V.tbl(which, "candidates")
    if not p.exists():
        return None
    c = pd.read_parquet(p, columns=["key", "mod"])
    return set(c.loc[c["mod"] == "EO", "key"])


def out_columns() -> list:
    dim = emb_dim()
    ctx = sorted(set(SC.CTX_COLS_V3) | set(eo_ctx_cols()))
    return (ID_COLS + [f"p_anom_{a}" for a in SC.s3()["archs"]] + ["p_anom", "p_vis", "p_tab", "p_anom_cal",
                                                                   "p_vis_cal", "p_tab_cal", "cause_probs"]
            + [f"emb_{j}" for j in range(dim)] + ["tv_mode", "tv_n_set", "n_modules"] + ctx + SC.V3_TABLE_COLS
            + EO_FEATS + ["pl_heldout", "oof_leaky_v1"])


def merge_eo(ir: pd.DataFrame, eo: pd.DataFrame, keys=None) -> pd.DataFrame:
    """Section 7.5 table = IR v3 rows + inherited v1 EO rows (every v1 EO row, cand_id / gt_idx untouched; `keys`
    restricts them in a smoke run). EO rows: view 'orig', domain 'EO', p_*_cal = raw, n_modules 0, thermal_v3
    columns 0.0, oof_leaky_v1 on train rows. IR rows: eo_* 0.0, EO-only ctx NaN."""
    cols = out_columns()
    dim = emb_dim()
    need = (["key", "split", "mod", "stem", "source", "cand_id", "gt_idx", "p_anom", "p_vis", "p_tab", "cause_probs",
             "tv_mode", "tv_n_set"] + [f"emb_{j}" for j in range(dim)] + eo_ctx_cols() + EO_FEATS)
    miss = [c for c in need if c not in eo.columns]
    if miss:
        raise KeyError(f"inherited v1 EO crop_cls_probs lacks columns {miss}")
    if len(eo) and not (eo["mod"] == "EO").all():
        raise ValueError("merge_eo: the inherited frame must hold EO rows only")
    e = eo[[c for c in eo.columns if c in set(need) or c.startswith("p_anom_")]].copy()
    if keys is not None:
        e = e[e["key"].isin(keys)].copy()
    e["view"], e["domain"] = "orig", "EO"
    for c in P_COLS:
        e[f"{c}_cal"] = e[c].astype(np.float32)
    e["n_modules"] = np.int64(0)
    e["pl_heldout"] = False
    e["oof_leaky_v1"] = (e["split"] == "train").to_numpy()
    for c in SC.V3_TABLE_COLS:
        e[c] = np.float32(0.0)
    i = ir.copy()
    i["oof_leaky_v1"] = False
    for c in EO_FEATS:
        i[c] = np.float32(0.0)
    for frame in (e, i):
        for c in cols:
            if c not in frame.columns:
                frame[c] = np.float32(np.nan)
    out = pd.concat([i[cols], e[cols]], ignore_index=True)
    for c in cols:
        if c.startswith(("p_", "emb_", "ctx_", "eo_")) or c in SC.V3_TABLE_COLS:
            out[c] = out[c].astype(np.float32)
    for c in ("cand_id", "gt_idx", "tv_n_set", "n_modules"):
        out[c] = out[c].astype(np.int64)
    for c in ("pl_heldout", "oof_leaky_v1"):
        out[c] = out[c].astype(bool)
    out = out.sort_values(["mod", "key", "view", "source", "gt_idx", "cand_id"]).reset_index(drop=True)
    if len(out) != len(i) + len(e):
        raise RuntimeError("merge_eo: row count changed")
    dup = int(out.duplicated(["key", "view", "source", "cand_id", "gt_idx"]).sum())
    if dup:
        raise RuntimeError(f"crop_cls_probs: {dup} duplicate (key, view, source, cand_id, gt_idx) rows")
    return out


def merge_eo_emb(ir_emb: pd.DataFrame, which_keys=None) -> pd.DataFrame:
    e = V.load_df(V.inh("v1_eo_cls_ckpts/test_crop_cls_emb_folds.parquet"))
    e = e[e["mod"] == "EO"].copy()
    if which_keys is not None:
        e = e[e["key"].isin(which_keys)].copy()
    e["view"], e["domain"] = "orig", "EO"
    cols = list(ir_emb.columns)
    miss = [c for c in cols if c not in e.columns]
    if miss:
        raise KeyError(f"inherited v1 EO crop_cls_emb_folds lacks columns {miss}")
    out = pd.concat([ir_emb, e[cols]], ignore_index=True)
    for c in ("cand_id", "gt_idx", "s3_fold"):
        out[c] = out[c].astype(np.int64)
    for c in cols:
        if c.startswith("emb_"):
            out[c] = out[c].astype(np.float32)
    return out.sort_values(["mod", "key", "source", "gt_idx", "cand_id", "s3_fold"]).reset_index(drop=True)


def state_frame(st: dict) -> pd.DataFrame:
    """Per-row scores + labels of the IR rows (kept rows only) for the ablation step."""
    df, keep = st["df"], st["keep"]
    cols = ["set", "row", "key", "split", "stem", "source", "view", "domain", "cand_id", "gt_idx", "target", "fold",
            "group", "n_modules", "pl_kind", "pl_image", "pl_fold", "tv_mode", "v3_score", "v2_zknn", "u_v2"]
    cols += [c for c in ("f_anom_obb", "f_anom_seg", "f_anom_obbg", "f_max_anom") if c in df.columns]
    s = df[cols].copy()
    s["p_anom"], s["p_vis"], s["p_tab"] = st["p_anom"], st["p_vis"], st["p_tab"]["all"]
    s["p_tab_v3"], s["p_tab_ctx"] = st["p_tab"]["v3"], st["p_tab"]["ctx"]
    for c in P_COLS:
        s[f"{c}_cal"] = st["cal"][f"{c}_cal"]
    for a, d in st["per_arch"].items():
        s[f"p_anom_{a}"], s[f"p_vis_{a}"], s[f"p_tabnn_{a}"] = d["P"], d["Pv"], d["Pt"]
    s["pl_heldout"] = st["heldout"]
    return s[keep].reset_index(drop=True)


def stage_flag():
    return V.LOGS / f"{SC.STAGE}.DONE"


def assemble_outputs() -> list:
    return [SC.OUT_OOF, SC.OUT_TEST, SC.OUT_TEST_EMB, SC.CALIB_PATH, SC.PCA_PATH, SC.STATE_PATH]


def assemble_signature(archs: list, folds: list, allow_partial: bool) -> dict:
    """Everything the assembled tables are a function of: the requested archs / folds, every prediction file and
    checkpoint, the crop-set builds, the strict folds, the inherited EO tables (+ the candidates tables a smoke run
    cuts them to) and the config keys read by `assemble`. Stage 4 / 5 key their own resume on the size / mtime of
    crop_cls_probs.parquet, so an unchanged assembly must not rewrite it."""
    c = SC.s3()
    return {
        "version": ASSEMBLE_VERSION, "archs": list(archs), "folds": [int(f) for f in folds],
        "allow_partial": bool(allow_partial), "smoke": bool(V.SMOKE),
        "preds": {f"{a}/{int(f)}/{p}": SC.file_sig(SC.pred_path(a, f, p)) for a in archs for f in folds for p in PARTS},
        "models": {f"{a}/{int(f)}": (_model_time(a, f) if SC.model_done(a, f) else None) for a in archs for f in folds},
        "crops": SC.crop_sig(), "strict_folds": SC.file_sig(V.folds_path()),
        "eo": {n: SC.file_sig(V.INH / "v1_eo_cls_ckpts" / n) for n in
               ("oof_crop_cls_probs.parquet", "test_crop_cls_probs.parquet", "test_crop_cls_emb_folds.parquet")},
        "cands": {w: SC.file_sig(V.tbl(w, "candidates")) for w in ("oof", "test")} if V.SMOKE else None,
        "cfg": {"all_archs": list(c["archs"]), "tab_hgb": dict(c["tab_hgb"]), "calibrate": c.get("calibrate"),
                "calib_min_pos": c["calib_min_pos"], "emb_dim": c["emb_dim"], "pl": dict(c["pl"]), "seed": SC.seed(),
                "pseudo_min_modules": V.cfg()["stage5"]["pseudo_min_modules"],
                "pseudo": {k: bool(V.cfg()["stage2"]["pseudo"].get(k, True)) for k in ("heldout_scoring", "crossfit")}},
    }


def assemble_fresh(sig: dict) -> bool:
    """The previous assembly is reusable: its report (written last) carries this signature and every output file is
    still the one that run wrote (size / mtime recorded in the report)."""
    if not SC.REPORT.exists():
        return False
    try:
        rep = json.loads(SC.REPORT.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        log(f"[assemble] {SC.REPORT} is not valid JSON ({e}) -> re-assembling")
        return False
    if rep.get("signature") != SC.norm_sig(sig):
        return False
    written = rep.get("output_sigs") or {}
    return all(p.exists() and written.get(str(p)) == SC.file_sig(p) for p in assemble_outputs())


def step_assemble(args) -> None:
    from threadpoolctl import threadpool_limits
    sig = assemble_signature(args.archs, args.folds, args.allow_partial)
    if not args.force and assemble_fresh(sig):
        log(f"[assemble] predictions, crop sets and config unchanged since {SC.read_meta(SC.REPORT).get('time')} "
            f"-> tables kept (--force to re-assemble)")
        return
    if not V.SMOKE and stage_flag().exists():            # tables are being rebuilt: the stage flag goes first
        stage_flag().unlink()
        log(f"[assemble] removed {stage_flag()} (re-assembling)")
    for stale in (SC.REPORT, SC.STATE_PATH):             # written last / read by `ablation`: a crashed re-assembly
        if stale.exists():                               # must not leave the previous run's pair behind
            stale.unlink()
    with V.timed("stage3v2/assemble/IR"), threadpool_limits(limits=4):
        ir, st = assemble_ir(args.archs, args.folds, args.allow_partial)
    all_archs = list(SC.s3()["archs"])
    complete = (set(st["per_arch"]) == set(all_archs) and st["folds"] == list(range(V.n_folds()))
                and bool(np.isfinite(st["p_anom"][(st["df"]["split"] == "train").to_numpy()]).all()))
    for col in ("p_anom_cal", "p_vis_cal", "p_tab_cal"):
        bad = int(ir[col].isna().sum())
        if bad:
            raise RuntimeError(f"assemble: {bad} IR rows without {col} (missing p_tab / p_vis predictions)")
    tabs = {}
    for which, split in (("oof", "train"), ("test", "test")):
        keys = smoke_eo_keys(which)
        eo = eo_v1_rows(which)
        tabs[which] = merge_eo(ir[ir["split"] == split], eo, keys)
        n_eo = int((tabs[which]["mod"] == "EO").sum())
        if keys is None and n_eo != len(eo):
            raise RuntimeError(f"{which}: {n_eo} EO rows written, v1 has {len(eo)}")
    emb = merge_eo_emb(emb_fold_frame_ir(st), smoke_eo_keys("test"))
    sf = state_frame(st)
    V.save_df(sf, SC.STATE_PATH)
    V.save_df(tabs["oof"], SC.OUT_OOF)
    V.save_df(tabs["test"], SC.OUT_TEST)
    V.save_df(emb, SC.OUT_TEST_EMB)
    y = st["df"]["target"].to_numpy()
    tr = (st["df"]["split"] == "train").to_numpy() & st["keep"]
    rows = {}
    for s_ in SC.TRAIN_SETS:
        m = tr & (st["df"]["set"] == s_).to_numpy() & (y >= 0)
        rows[s_] = {k: SC.bin_metrics(y[m], v[m]) for k, v in (("p_anom", st["p_anom"]), ("p_vis", st["p_vis"]),
                                                              ("p_tab", st["p_tab"]["all"]))}
    rep = {"time": SC.now(), "smoke": V.SMOKE, "schedule": V.cfg().get("schedule"), "archs": list(st["per_arch"]),
           "folds": st["folds"], "complete": bool(complete), "tta": list(SC.s3()["tta"]),
           "rows": {"oof": len(tabs["oof"]), "test": len(tabs["test"]), "emb_folds": len(emb),
                    "oof_ir": int((tabs["oof"]["mod"] == "IR").sum()), "test_ir": int((tabs["test"]["mod"] == "IR").sum()),
                    "oof_ir_unpredicted": int((~st["keep"] & (st["df"]["split"] == "train").to_numpy()).sum()),
                    "test_pl_heldout": int(st["heldout"].sum()),
                    "test_pl_images_rows": int(st["df"]["pl_image"].fillna(False).to_numpy(bool)[st["test_idx"]].sum())},
           "per_set": rows, "alignment": st["align"], "pca": st["pca"], "tab_hgb": st["tab_rep"],
           "calibration": {d: {k: v for k, v in st["calib"][d].items() if k not in P_COLS}
                           for d in IR_DOMAINS if d in st["calib"]},
           "crop_sig": SC.crop_sig(), "outputs": {"oof": str(SC.OUT_OOF), "test": str(SC.OUT_TEST),
                                                  "emb_folds": str(SC.OUT_TEST_EMB), "state": str(SC.STATE_PATH),
                                                  "columns": list(tabs["oof"].columns)},
           "signature": SC.norm_sig(sig), "output_sigs": {str(p): SC.file_sig(p) for p in assemble_outputs()}}
    if assemble_signature(args.archs, args.folds, args.allow_partial) != sig:
        raise RuntimeError("assemble: a prediction file, checkpoint or crop set changed while the tables were being "
                           "assembled - re-run `python src/s3v2_infer.py --steps assemble,ablation`")
    V.write_json(SC.REPORT, rep)
    log(f"[assemble] {len(tabs['oof'])} OOF rows ({rep['rows']['oof_ir']} IR) -> {SC.OUT_OOF}")
    log(f"[assemble] {len(tabs['test'])} test rows ({rep['rows']['test_ir']} IR, {rep['rows']['test_pl_heldout']} "
        f"held-out scored) -> {SC.OUT_TEST}")
    for s_ in SC.TRAIN_SETS:
        r = rows[s_]
        log(f"   {s_:7s} AUPRC p_anom {r['p_anom']['auprc']} p_vis {r['p_vis']['auprc']} p_tab {r['p_tab']['auprc']} "
            f"(n {r['p_anom']['n']}, pos {r['p_anom']['n_pos']})")
    for d in IR_DOMAINS:
        if d in st["calib"]:
            cd = st["calib"][d]
            log(f"   calib {d}: fit_set {cd['fit_set']} n {cd['n_fit']} pos {cd['n_fit_pos']} p_anom "
                f"a={cd['p_anom']['all']['a']:.3f} b={cd['p_anom']['all']['b']:.3f} ({cd['p_anom']['all']['status']})")


# ============================================================================ ablation
def _mm(y, p) -> dict:
    p = np.asarray(p, np.float64)
    ok = np.isfinite(p)
    d = SC.bin_metrics(np.asarray(y)[ok], p[ok])
    return {k: d[k] for k in ("auprc", "auroc", "n", "n_pos")}


def ablation_report(s: pd.DataFrame, archs: list) -> dict:
    """Section 7.4 ablation from the per-row state frame (pure; unit-tested on synthetic frames)."""
    min_mod = int(V.cfg()["stage5"]["pseudo_min_modules"])
    score_cols = (["p_anom", "p_vis", "p_tab", "p_anom_cal", "p_tab_v3", "p_tab_ctx"]
                  + [f"p_anom_{a}" for a in archs if f"p_anom_{a}" in s.columns] + ["v3_score", "v2_zknn"])
    y = s["target"].to_numpy(np.int64)
    lab = (y == 0) | (y == 1)
    split, view, src = s["split"].to_numpy(), s["view"].to_numpy(), s["source"].to_numpy()
    fold, grp, nmod = s["fold"].to_numpy(np.int64), s["group"].fillna("").to_numpy(), s["n_modules"].to_numpy(np.int64)
    sc = {c: s[c].to_numpy(np.float64) for c in score_cols}

    def block(m):
        return {c: _mm(y[m], sc[c][m]) for c in score_cols}

    rep = {"score_cols": score_cols, "array_min_modules": min_mod, "views": {}}
    for d in IR_DOMAINS:
        v = DOMAIN_VIEW[d]
        dv = {}
        for so in ("gt", "cand"):
            m = (split == "train") & (view == v) & (src == so) & lab
            dv[so] = {"all": block(m),
                      "array": block(m & (nmod >= min_mod)),
                      "by_fold": {str(int(k)): block(m & (fold == k)) for k in sorted(set(fold[m].tolist()))},
                      "by_group": {g: block(m & (grp == g)) for g in sorted(set(grp[m].tolist())) if g}}
        rep["views"][v] = {"domain": d, **dv}
    te = split == "test"
    tst = {}
    for d in IR_DOMAINS:
        m = te & (s["domain"].to_numpy() == d)
        r = {"n_rows": int(m.sum()), "n_images": int(s.loc[m, "key"].nunique()),
             "n_pl_heldout": int(s.loc[m, "pl_heldout"].sum())}
        if "f_anom_obb" in s.columns:
            h = m & (s["f_anom_obb"].fillna(0).to_numpy(np.float64) >= 0.5)
            r["n_f_anom_obb_ge_0.5"] = int(h.sum())
            for c in ("p_anom", "p_anom_cal", "p_vis", "p_tab"):
                r[f"median_{c}_f_anom_obb_ge_0.5"] = float(np.nanmedian(s.loc[h, c])) if h.any() else None
        for c in ("p_anom", "p_anom_cal"):
            x = s.loc[m, c].to_numpy(np.float64)
            r[f"share_{c}_ge_0.5"] = float((x >= 0.5).mean()) if len(x) else None
        tst[d] = r
    rep["test"] = tst
    rep["note"] = ("orig view = IR_gray, agc view = IR_pseudo (AGC copy of the train image); v1 reference: median "
                   "p_anom 0.02 on pseudo-colour test candidates with f_anom_obb >= 0.5")
    return rep


def step_ablation(args) -> None:
    s = V.load_df(SC.STATE_PATH) if SC.STATE_PATH.exists() else None
    if s is None or not SC.REPORT.exists():
        raise FileNotFoundError(f"{SC.STATE_PATH} / {SC.REPORT} missing - run `python src/s3v2_infer.py --steps "
                                f"assemble` first")
    arep = V.read_json(SC.REPORT)
    rep = ablation_report(s, list(arep["archs"]))
    rep.update(time=SC.now(), smoke=V.SMOKE, archs=arep["archs"], folds=arep["folds"], complete=arep["complete"],
               tab_hgb=arep.get("tab_hgb"), calibration=V.read_json(SC.CALIB_PATH) if SC.CALIB_PATH.exists() else None)
    V.write_json(SC.ABLATION, rep)
    for v, d in rep["views"].items():
        a = d["cand"]["all"]
        log(f"[ablation] {d['domain']} ({v}) cand AUPRC p_anom {a['p_anom']['auprc']} p_vis {a['p_vis']['auprc']} "
            f"p_tab {a['p_tab']['auprc']} v3_score {a['v3_score']['auprc']} v2_zknn {a['v2_zknn']['auprc']} | array "
            f"p_anom {d['cand']['array']['p_anom']['auprc']} (n_pos {d['cand']['array']['p_anom']['n_pos']})")
    for dname, r in rep["test"].items():
        log(f"[ablation] test {dname}: {r['n_rows']} rows, median p_anom at f_anom_obb >= 0.5: "
            f"{r.get('median_p_anom_f_anom_obb_ge_0.5')} (n {r.get('n_f_anom_obb_ge_0.5')})")
    outs = [SC.OUT_OOF, SC.OUT_TEST, SC.OUT_TEST_EMB, SC.CALIB_PATH, SC.PCA_PATH]
    missing = [str(p) for p in outs if not p.exists()]
    if V.SMOKE:
        log("[ablation] smoke run: STAGE_3.DONE is left to the driver")
    elif arep["complete"] and not missing:
        V.mark_done(SC.STAGE, {"oof_rows": arep["rows"]["oof"], "test_rows": arep["rows"]["test"],
                               "archs": arep["archs"], "folds": arep["folds"],
                               "auprc_cand_orig": rep["views"]["orig"]["cand"]["all"]["p_anom"]["auprc"],
                               "auprc_cand_agc": rep["views"]["agc"]["cand"]["all"]["p_anom"]["auprc"]})
        log(f"[ablation] {stage_flag()} written")
    else:
        log(f"[ablation] STAGE_3.DONE NOT written: complete={arep['complete']} (archs {arep['archs']}, folds "
            f"{arep['folds']}), missing outputs {missing}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", default="predict,assemble,ablation")
    ap.add_argument("--folds", default=None, help="comma list (default: V.run_folds())")
    ap.add_argument("--archs", default=None, help="comma list (default: all of stage3.archs)")
    ap.add_argument("--parts", default=",".join(PARTS))
    ap.add_argument("--force", action="store_true",
                    help="predict: recompute existing prediction files; assemble: rewrite up-to-date tables")
    ap.add_argument("--allow-partial", action="store_true", help="assemble with missing fold predictions")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    bad = sorted(set(steps) - {"predict", "assemble", "ablation"})
    if bad:
        ap.error(f"unknown steps {bad} (choose from predict, assemble, ablation)")
    args.archs = [a.strip() for a in (args.archs or ",".join(SC.s3()["archs"])).split(",") if a.strip()]
    unknown = sorted(set(args.archs) - set(SC.s3()["archs"]))
    if unknown:
        ap.error(f"unknown archs {unknown} (stage3.archs: {sorted(SC.s3()['archs'])})")
    args.folds = V.run_folds() if args.folds is None else [int(f) for f in args.folds.split(",") if f.strip()]
    args.parts = [p.strip() for p in args.parts.split(",") if p.strip()]
    badp = sorted(set(args.parts) - set(PARTS))
    if badp:
        ap.error(f"unknown parts {badp} (choose from {PARTS})")
    log(f"[s3v2_infer] steps {steps} archs {args.archs} folds {args.folds} | {SC.env_info()}")
    if "predict" in steps:
        step_predict(args)
    if "assemble" in steps:
        step_assemble(args)
    if "ablation" in steps:
        step_ablation(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
