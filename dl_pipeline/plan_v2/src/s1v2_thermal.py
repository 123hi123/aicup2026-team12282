# -*- coding: utf-8 -*-
"""Stage 1b of plan_v2 (contract: SCHEMAS_V2.md sections 5.1, 5.4, 5.5, WP-B): thermal_v3 reference tables, ECDF
references, Stage-1 validation + gates, detrend visualisation.

    python src/s1v2_thermal.py [--steps features,ecdf,validate,vis] [--workers N] [--limit N]

    features  cache/thermal_v3_train_gt.parquet   one row per train IR GT object and view (orig | agc)
              cache/thermal_v3_test_ref.parquet   one row per scale quad of every test IR image (label-free)
    ecdf      cache/thermal_v3_ecdf.json          references IR_gray / IR_pseudo / IR_pseudo_test (fallback: false)
    validate  diagnostics/thermal_v3_validation.{json,md}, diagnostics/ir_detrend_validation.json; sets the AUTO
              `fallback` flags of the ECDF file; evaluates the gates of section 5.5
    vis       diagnostics/vis_detrend_vs_v1/{stem}.jpg

There is no --force: a product is rebuilt when it is missing or when its inputs changed (the S1_cache completion
marker, cfg.stage1.thermal_v3 / validate, thermal_v3.py); `run_v2.sh --only 1 --force` deletes the products first.
Exit codes: 0 ok; 2 the S1_cache products are missing / stale; 3 a HARD gate failed (never retried by the driver).
logs/STAGE_1.DONE is written only by a full run (no --limit) whose products all exist and whose HARD gates passed.
`--limit N`: reads / writes under V.SCRATCH/s1_limit (after `s1v2_cache.py --limit N`), gates are reported only.
CPU only (~8 min with 24 workers).
"""
from __future__ import annotations

import v2common as V  # noqa: I001  (must be the first project import, rule R2)

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import s1v2_cache as S1C
import thermal_v2 as TV
import thermal_v3 as T3
import v2_preproc as VP

C = V.C
STAGE = "STAGE_1"
STEPS = ("features", "ecdf", "validate", "vis")
GT_META = ["key", "stem", "view", "domain", "gt_idx", "label", "cause", "group", "fold", "segment", "n_modules"]
TEST_META = ["key", "stem", "domain", "quad_idx", "f_anom_obb_v1"]
FEAT_ALL = T3.FEATURE_COLS_V3 + T3.AUX_COLS_V3 + T3.LEGACY_COLS
HEAD_SCORES = ["v3_score", "u3", "u3_d99", "u3_z95", "u3_hot", "v3_zmax", "v2_score", "u_v2", "v2_zknn"]
DOMAINS4 = ("train_orig", "train_agc", "test_gray", "test_pseudo")


REBUILT: list = []                                    # steps that (re)computed their product in this process


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] s1v2_thermal: {msg}", flush=True)


def _f(x, nd: int = 4):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, nd) if math.isfinite(x) else None


# ----------------------------------------------------------------------------- paths
class Paths:
    def __init__(self, limit: int):
        self.limit = int(limit)
        self.root = S1C.cache_root(limit)
        self.img_root = S1C.limit_root() if limit else None
        self.diag = (S1C.limit_root() / "diagnostics") if limit else V.MAIN_DIAG
        self.gt = self.root / "thermal_v3_train_gt.parquet"
        self.test = self.root / "thermal_v3_test_ref.parquet"
        self.ecdf = self.root / "thermal_v3_ecdf.json"
        self.val_json = self.diag / "thermal_v3_validation.json"
        self.val_md = self.diag / "thermal_v3_validation.md"
        self.det_json = self.diag / "ir_detrend_validation.json"
        self.vis = self.diag / "vis_detrend_vs_v1"
        self.meta = S1C.work_dir(limit) / "thermal_meta.json"


def _hash(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else json.dumps(p, sort_keys=True, default=str).encode("utf-8"))
    return h.hexdigest()[:16]


def feature_hash(cache_hash: str) -> str:
    c = V.cfg()
    return _hash(cache_hash, c["stage1"]["thermal_v3"], Path(T3.__file__).read_bytes())


def _meta(P: Paths) -> dict:
    return V.read_json(P.meta) if P.meta.exists() else {}


def _set_meta(P: Paths, **kw) -> None:
    m = _meta(P)
    m.update(kw)
    V.write_json(P.meta, m)


def _unlink(p: Path) -> None:
    if p.exists():
        V.guard_write(p).unlink()


# ----------------------------------------------------------------------------- image access (cache or --limit tree)
def _imread(path: Path, flag: int, what: str) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing ({what}; produced by S1_cache)")
    im = cv2.imread(str(path), flag)
    if im is None:
        raise FileNotFoundError(f"{path} exists but cannot be decoded (re-run S1_cache --force)")
    return im


def load_view(split: str, stem: str, view: str, img_root) -> tuple:
    """(gray uint8 HxW, mask bool, rgb uint8 HxWx3 for the white-core feature) of an image view."""
    mask = V.load_mask(split, "IR", stem)
    if view == "orig":
        return V.load_ir("gray", split, stem), mask, C.read_rgb(C.raw_path(split, "IR", stem))
    gray = _imread(S1C.cache_path("agc_gray", split, stem, img_root), cv2.IMREAD_GRAYSCALE, "AGC copy, gray")
    bgr = _imread(S1C.cache_path("agc_rgb", split, stem, img_root), cv2.IMREAD_COLOR, "AGC copy, pseudo-colour JPEG")
    return gray, mask, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ----------------------------------------------------------------------------- features
def _feat_work(task) -> pd.DataFrame:
    split, stem, quads, extra, img_root = task
    img_root = Path(img_root) if img_root else None
    key = C.key_of(split, "IR", stem)
    parts = []
    for view in (("orig", "agc") if split == "train" else ("orig",)):
        gray, mask, rgb = load_view(split, stem, view, img_root)
        df = T3.ir_module_features_v3(gray, quads, mask, rgb).reset_index(drop=True)
        df.insert(0, "idx", np.arange(len(quads)))
        df.insert(0, "domain", V.domain_of(key, view))
        df.insert(0, "view", view)
        df.insert(0, "stem", stem)
        df.insert(0, "key", key)
        for k, v in extra.items():
            df[k] = v
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def _causes(labels: list, reasons: list) -> list:
    """Cause cluster of every hotspot GT sentence by BANK LOOKUP only (rule R10: never the live BERTScore path)."""
    from stage5_decide import cluster_of_sentence
    memo, out = {}, []
    for lb, rs in zip(labels, reasons):
        if lb != "hotspot":
            out.append(None)
            continue
        if rs not in memo:
            memo[rs] = cluster_of_sentence(rs, lb, allow_live=False)
        out.append(memo[rs])
    return out


def step_features(P: Paths, workers: int, fhash: str) -> tuple:
    if P.gt.exists() and P.test.exists() and _meta(P).get("features_hash") == fhash:
        log(f"[features] {P.gt.name} + {P.test.name} exist for the current inputs -> skip")
        return pd.read_parquet(P.gt), pd.read_parquet(P.test)
    S1C.invalidate_stage_flag(P.limit, "the thermal_v3 tables are rebuilt")
    for p in (P.gt, P.test, P.ecdf, P.val_json, P.val_md, P.det_json):   # everything downstream is stale
        _unlink(p)
    gt = C.load_gt("IR")
    tr_stems, te_stems = S1C.stems_of("train", P.limit), S1C.stems_of("test", P.limit)
    img_root = str(P.img_root) if P.img_root else None
    tasks, gt_rows = [], []
    for s in tr_stems:
        objs = gt[C.key_of("train", "IR", s)]
        if not objs:
            continue
        tasks.append(("train", s, [np.asarray(o["points"], np.float64) for o in objs], {}, img_root))
        for i, o in enumerate(objs):
            gt_rows.append((s, i, o["label"], (o.get("reason") or "").strip()))
    n_train_tasks = len(tasks)
    for s in te_stems:
        quads, fo, _ = VP.scale_quads_info("test", s)
        if quads:
            tasks.append(("test", s, quads, {"f_anom_obb_v1": fo}, img_root))
    t0 = time.time()
    with V.timed(f"S1_thermal/features ({len(tasks)} images, {workers} workers)"):
        with V.pool(min(workers, max(len(tasks), 1))) as pool:
            res = pool.map(_feat_work, tasks, chunksize=4)
    # ---- train GT table
    tr = pd.concat(res[:n_train_tasks], ignore_index=True)
    g = pd.DataFrame(gt_rows, columns=["stem", "gt_idx", "label", "reason"])
    g["cause"] = _causes(list(g["label"]), list(g["reason"]))
    n_hot = int((g["label"] == "hotspot").sum())
    n_cause = int(g["cause"].notna().sum())
    if n_cause < n_hot:
        log(f"[features] WARN: {n_hot - n_cause}/{n_hot} hotspot GT sentences are not in the sentence bank "
            f"(cause = None for them)")
    tr = tr.rename(columns={"idx": "gt_idx"}).merge(g.drop(columns=["reason"]), on=["stem", "gt_idx"], how="left",
                                                    validate="many_to_one")
    if tr["label"].isna().any():
        raise RuntimeError("thermal_v3_train_gt: feature rows without a GT object (stem / gt_idx mismatch)")
    grp, fo, seg = C.groups(), V.fold_of(), V.segment_of()
    tr["group"] = tr["stem"].map(grp)
    tr["fold"] = tr["stem"].map(fo).astype("int64")
    tr["segment"] = tr["stem"].map(seg)
    tr["n_modules"] = tr.groupby(["stem", "view"])["gt_idx"].transform("size").astype("int64")
    tr = tr[GT_META + FEAT_ALL].sort_values(["stem", "view", "gt_idx"], kind="stable",
                                            ascending=[True, False, True]).reset_index(drop=True)
    n_obj = len(g)
    if len(tr) != 2 * n_obj or tr.duplicated(["key", "view", "gt_idx"]).any():
        raise RuntimeError(f"thermal_v3_train_gt: {len(tr)} rows, expected 2 x {n_obj} unique (key, view, gt_idx)")
    # ---- test reference table
    if len(res) > n_train_tasks:
        te = pd.concat(res[n_train_tasks:], ignore_index=True).rename(columns={"idx": "quad_idx"})
        te = te[TEST_META + FEAT_ALL].sort_values(["stem", "quad_idx"], kind="stable").reset_index(drop=True)
    else:
        te = pd.DataFrame({c: pd.Series(dtype="object" if c in ("key", "stem", "domain") else "float64")
                           for c in TEST_META + FEAT_ALL})
    n_noq = len(te_stems) - te["stem"].nunique()
    V.save_df(tr, P.gt)
    V.save_df(te, P.test)
    REBUILT.append("features")
    _set_meta(P, features_hash=fhash, features_time=time.strftime("%Y-%m-%d %H:%M:%S"))
    log(f"[features] {len(tr)} train GT rows ({n_obj} objects x 2 views, {n_hot} hotspots, {n_cause} with a cause) "
        f"-> {P.gt}; {len(te)} test reference rows of {te['stem'].nunique()} images ({n_noq} test images without a "
        f"scale quad) -> {P.test}  ({time.time() - t0:.0f}s)")
    return tr, te


# ----------------------------------------------------------------------------- ECDF references
def step_ecdf(P: Paths, tr: pd.DataFrame, te: pd.DataFrame, fhash: str) -> dict:
    if P.ecdf.exists() and _meta(P).get("ecdf_hash") == fhash:
        log(f"[ecdf] {P.ecdf.name} exists for the current features -> skip")
        return V.read_json(P.ecdf)
    S1C.invalidate_stage_flag(P.limit, "the thermal_v3 ECDF references are rebuilt")
    for p in (P.val_json, P.val_md, P.det_json):
        _unlink(p)
    cols = T3.ecdf_cols()
    src = {"IR_gray": tr[tr["view"] == "orig"], "IR_pseudo": tr[tr["view"] == "agc"],
           "IR_pseudo_test": te[te["domain"] == "IR_pseudo"]}
    refs = {}
    for name, d in src.items():
        if len(d) < 50:
            raise RuntimeError(f"[ecdf] reference {name} has only {len(d)} modules - cannot build an ECDF "
                               f"({'increase --limit' if P.limit else 'the Stage-1 tables are incomplete'})")
        refs[name] = T3.build_reference(d)
    e = {"refs": refs, "cols": cols, "score_cols": T3.score_cols(), "level_cols": T3.level_cols(),
         "fallback": {n: False for n in T3.ECDF_REFS},
         "n_modules": {n: int(len(d)) for n, d in src.items()}, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    V.write_json(P.ecdf, e)
    _set_meta(P, ecdf_hash=fhash)
    REBUILT.append("ecdf")
    log(f"[ecdf] references {e['n_modules']} over {cols} -> {P.ecdf}")
    return e


# ----------------------------------------------------------------------------- validation helpers
def auc(y: np.ndarray, s: np.ndarray):
    """AUROC by the rank statistic (ties -> mid ranks); None without both classes."""
    from scipy.stats import rankdata
    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return None
    r = rankdata(np.asarray(s, dtype=np.float64))
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def topk_stats(img: np.ndarray, y: np.ndarray, s: np.ndarray, top_k: int) -> dict:
    """Per-image ranking quality over the images with h >= 1 hotspots. Ties are broken pessimistically (panels
    before hotspots on equal score).
      exact        share of images whose h highest-scored modules are exactly the h hotspots (v1 "top-k")
      recall_at_k  hotspots found among the h highest-scored modules / hotspots
      topk_recall  hotspots found among the max(h, top_k) highest-scored modules / hotspots"""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=np.float64)
    order = np.lexsort((y, -s, img))
    img_s, y_s = np.asarray(img)[order], y[order]
    n_img = n_exact = n_hot = hit_h = hit_k = 0
    start = np.r_[0, np.nonzero(img_s[1:] != img_s[:-1])[0] + 1, len(img_s)]
    for a, b in zip(start[:-1], start[1:]):
        yy = y_s[a:b]
        h = int(yy.sum())
        if h == 0:
            continue
        hh = int(yy[:h].sum())
        n_img += 1
        n_hot += h
        n_exact += int(hh == h)
        hit_h += hh
        hit_k += int(yy[:max(h, int(top_k))].sum())
    if n_img == 0:
        return {"n_img": 0, "n_hot": 0, "exact": None, "recall_at_k": None, "topk_recall": None}
    return {"n_img": n_img, "n_hot": n_hot, "exact": _f(n_exact / n_img), "recall_at_k": _f(hit_h / n_hot),
            "topk_recall": _f(hit_k / n_hot)}


def score_frame(d: pd.DataFrame, ref_domain: str, split: str, ecdf: dict) -> pd.DataFrame:
    """`d` + the level columns of its reference + the v1 reference scores (v2_score in the same reference)."""
    lv = T3.ecdf_levels(d, ref_domain, split, ecdf)
    out = pd.concat([d.reset_index(drop=True), lv.reset_index(drop=True)], axis=1)
    out["v3_score"] = out["u3_raw"]                        # the gate statistic is the raw v3 level (section 5.5)
    ref = ecdf["refs"][T3.ecdf_ref(ref_domain, split)]
    out["v2_score"] = TV.v2_score(out, ecdf={c: ref[c] for c in T3.V2_ECDF_COLS})   # plain means + 0.5 * sat
    return out


def eval_scores(d: pd.DataFrame, cols: list, top_k: int) -> dict:
    y = (d["label"] == "hotspot").to_numpy()
    img = d["key"].to_numpy()
    out = {"n_modules": int(len(d)), "n_hot": int(y.sum()), "n_img": int(d["key"].nunique())}
    for c in cols:
        s = d[c].to_numpy(np.float64)
        out[c] = {"auc": _f(auc(y, s)), **{k: v for k, v in topk_stats(img, y, s, top_k).items()
                                           if k in ("exact", "recall_at_k", "topk_recall")}}
    return out


def _q3(v) -> dict:
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"p10": None, "p50": None, "p90": None, "n": 0}
    a, b, c = np.percentile(v, [10, 50, 90])
    return {"p10": _f(a), "p50": _f(b), "p90": _f(c), "n": int(v.size)}


def _img_stat_work(task) -> dict:
    split, stem = task
    g = V.load_ir("gray", split, stem)
    v = g[V.load_mask(split, "IR", stem)]
    if v.size == 0:
        return {"split": split, "stem": stem, "iqr": float("nan"), "median": float("nan"), "frac240": 0.0,
                "frac245": 0.0, "frac250": 0.0}
    q25, q50, q75 = np.percentile(v, [25, 50, 75])
    return {"split": split, "stem": stem, "iqr": float(q75 - q25), "median": float(q50),
            "frac240": float((v >= 240).mean()), "frac245": float((v >= 245).mean()),
            "frac250": float((v >= 250).mean())}


def _gate(name: str, level: str, ok, value, rule: str, on_fail: str) -> dict:
    return {"gate": name, "level": level, "ok": None if ok is None else bool(ok), "value": value, "rule": rule,
            "on_failure": on_fail}


def _in(x, rng) -> bool:
    return x is not None and math.isfinite(x) and float(rng[0]) <= x <= float(rng[1])


# ----------------------------------------------------------------------------- validate
def step_validate(P: Paths, tr: pd.DataFrame, te: pd.DataFrame, ecdf: dict, workers: int, vhash: str) -> dict:
    c1 = V.cfg()["stage1"]
    vc, acc = c1["validate"], c1["agc"]["accept"]
    top_k, arr_min = int(vc["top_k"]), int(vc["array_min_modules"])
    # the validation rewrites the `fallback` flags of the ECDF file and re-evaluates the gates: until it has
    # finished (and passed) the stage is not done
    S1C.invalidate_stage_flag(P.limit, "the Stage-1 validation is re-run")
    det = V.load_df(S1C.detrend_info_path(P.limit))
    agc = V.load_df(S1C.agc_info_path(P.limit))
    gates = []

    # ---- 1. thermal_v3 vs v2 on the train GT modules (orig = IR_gray reference, agc = IR_pseudo reference)
    ecdf["fallback"] = {n: False for n in T3.ECDF_REFS}
    frames = {"orig": score_frame(tr[tr["view"] == "orig"], "IR_gray", "train", ecdf),
              "agc": score_frame(tr[tr["view"] == "agc"], "IR_pseudo", "train", ecdf)}
    score_cols = ["v3_score", "u3_d99", "u3_z95", "u3_hot", "v3_zmax", "v2_score", "u_v2", "v2_zknn"] \
        + T3.FEATURE_COLS_V3
    views = {}
    for view, d in frames.items():
        sub = {"ALL": d, f"array(n_modules>={arr_min})": d[d["n_modules"] >= arr_min]}
        hot_groups = sorted(d.loc[d["label"] == "hotspot", "group"].unique())
        for gname in hot_groups:
            sub[gname] = d[d["group"] == gname]
        views[view] = {k: eval_scores(x, score_cols, top_k) for k, x in sub.items() if len(x)}
    # AUTO gate: fall back to max(u3_raw, u_v2) where the v3 level ranks worse than the v2 level
    fb_detail = {}
    fb_tol = float(vc.get("fallback_tol", 0.0))
    for ref, view in (("IR_gray", "orig"), ("IR_pseudo", "agc")):
        worse = []
        for sname in ("ALL", "G02"):
            r = views[view].get(sname)
            if r is None or r["v3_score"]["topk_recall"] is None:
                continue
            if r["v3_score"]["topk_recall"] < r["u_v2"]["topk_recall"] - fb_tol:
                worse.append(sname)
            fb_detail.setdefault(ref, {})[sname] = {"u3_raw": r["v3_score"]["topk_recall"],
                                                    "u_v2": r["u_v2"]["topk_recall"]}
        ecdf["fallback"][ref] = bool(worse)
        gates.append(_gate(f"thermal_v3 vs v2 ({ref})", "AUTO", True, {"fallback": bool(worse), "worse_on": worse,
                                                                      **fb_detail.get(ref, {})},
                           f"top-k recall of u3_raw >= top-k recall of u_v2 - {fb_tol} overall and on G02",
                           "u3 = max(u3_raw, u_v2) in that reference"))
    ecdf["fallback"]["IR_pseudo_test"] = ecdf["fallback"]["IR_pseudo"]
    # the final u3 (after the fallback) on the same subsets
    for view, ref_dom in (("orig", "IR_gray"), ("agc", "IR_pseudo")):
        d = frames[view]
        d["u3"] = T3.ecdf_levels(d, ref_dom, "train", ecdf)["u3"].to_numpy()
        sub = {"ALL": d, f"array(n_modules>={arr_min})": d[d["n_modules"] >= arr_min]}
        for gname in sorted(d.loc[d["label"] == "hotspot", "group"].unique()):
            sub[gname] = d[d["group"] == gname]
        for k, x in sub.items():
            if len(x):
                views[view][k]["u3"] = eval_scores(x, ["u3"], top_k)["u3"]
    zero = {}
    for view, d in frames.items():
        z = d["v2_zknn"].to_numpy() == 0
        hot = (d["label"] == "hotspot").to_numpy()
        zero[view] = {"hotspot": _f(z[hot].mean()) if hot.any() else None,
                      "solar_panel": _f(z[~hot].mean()) if (~hot).any() else None}
    r_all = views["agc"]["ALL"]["v3_score"]
    gates.append(_gate("thermal_v3 targets", "WARN",
                       (r_all["auc"] or 0) >= float(vc["accept_auc_pseudo"])
                       and (r_all["topk_recall"] or 0) >= float(vc["accept_topk_pseudo"]),
                       {"auc": r_all["auc"], "topk_recall": r_all["topk_recall"], "exact": r_all["exact"]},
                       f"AGC copy: AUROC >= {vc['accept_auc_pseudo']} and top-k recall >= {vc['accept_topk_pseudo']}",
                       "reported"))

    # ---- 2. AGC calibration against the real pseudo-colour test images
    te_stems = S1C.stems_of("test", P.limit)
    with V.pool(min(workers, max(len(te_stems), 1))) as pool:
        ts = pd.DataFrame(pool.map(_img_stat_work, [("test", s) for s in te_stems], chunksize=16))
    ts["pseudo"] = [V.is_pseudo(C.key_of("test", "IR", s)) for s in ts["stem"]]
    tp = ts[ts["pseudo"]]
    arr = agc[agc["n_modules"] >= arr_min]

    def agc_block(d):
        if not len(d):
            return {"n": 0}
        return {"n": int(len(d)), "iqr_pre_p50": _f(d["iqr_pre"].median()), "iqr_post": _q3(d["iqr_post"]),
                "k_p50": _f(d["k"].median()), "k2_p50": _f(d["k2"].median()),
                "frac240_pre_mean": _f(d["frac240_pre"].mean()), "frac240_mean": _f(d["frac240"].mean()),
                "frac245_mean": _f(d["frac245"].mean()), "frac250_mean": _f(d["frac250"].mean()),
                "frac240": _q3(d["frac240"]), "pal_err_p50": _f(d["pal_err"].median()),
                "forced_inversions": int(d["pal_method"].astype(str).str.startswith("forced").sum())}
    agc_cal = {"eval_copies_all": agc_block(agc), f"eval_copies_array(n_modules>={arr_min})": agc_block(arr),
               "test_pseudo_real": {"n": int(len(tp)), "iqr": _q3(tp["iqr"]), "median": _q3(tp["median"]),
                                    "frac240_mean": _f(tp["frac240"].mean()), "frac245_mean": _f(tp["frac245"].mean()),
                                    "frac250_mean": _f(tp["frac250"].mean()), "frac240": _q3(tp["frac240"])},
               "accept": acc}
    iqr_arr = float(arr["iqr_post"].median()) if len(arr) else float("nan")
    f240, f250 = float(agc["frac240"].mean()), float(agc["frac250"].mean())
    gates.append(_gate("AGC contrast", "HARD", _in(iqr_arr, acc["iqr_array"]), _f(iqr_arr),
                       f"median iqr_post of eval copies with n_modules >= {arr_min} in {list(acc['iqr_array'])}",
                       "tune stage1.agc.iqr_target"))
    gates.append(_gate("AGC saturation", "HARD", _in(f240, acc["frac240"]) and _in(f250, acc["frac250"]),
                       {"frac240": _f(f240), "frac250": _f(f250)},
                       f"all eval copies: mean frac240 in {list(acc['frac240'])}, mean frac250 in "
                       f"{list(acc['frac250'])}", "tune stage1.agc.clip_frac / k2_max"))

    # ---- 3. detrend channels per domain
    det = det.copy()
    det["pseudo"] = [V.is_pseudo(k) for k in det["key"]]
    det["dom"] = np.where(det["split"] == "train", np.where(det["view"] == "agc", "train_agc", "train_orig"),
                          np.where(det["pseudo"], "test_pseudo", "test_gray"))
    det["n_modules"] = det["stem"].map(agc.set_index("stem")["n_modules"])
    det["mm_ratio"] = det["mm_std_post"] / det["mm_std_pre"].where(det["mm_std_pre"] > 0)
    sig_max = float(c1["detrend"]["sigma_max_px"])
    s_lo, s_hi = (float(x) for x in vc["sigma_rel_range"])
    dom_stats = {}
    for dom in DOMAINS4:
        d = det[det["dom"] == dom]
        if not len(d):
            dom_stats[dom] = {"n": 0}
            continue
        qd = d[d["scale_src"] == "quads"]
        dom_stats[dom] = {
            "n": int(len(d)), "sigma_rel": _q3(d["sigma_rel"]), "s_norm": _q3(d["s_norm"]),
            "ch1_p999": _q3(d["ch1_p999"]), "ch2_p99": _q3(d["ch2_p99"]),
            "share_scale_src_mask": _f((d["scale_src"] == "mask").mean()),
            "share_sigma_at_max": _f((d["sigma_px"] >= sig_max - 1e-6).mean()),
            "share_sigma_rel_in_range_quads": _f(((qd["sigma_rel"] >= s_lo - 1e-9) & (qd["sigma_rel"] <= s_hi + 1e-9))
                                                 .mean()) if len(qd) else None,
            "mm_std_pre_p50": _f(d["mm_std_pre"].median()), "mm_std_post_p50": _f(d["mm_std_post"].median()),
            "mm_std_ratio_p50": _f(d["mm_ratio"].median())}
        sh = dom_stats[dom]["share_sigma_rel_in_range_quads"]
        gates.append(_gate(f"sigma ({dom})", "WARN", sh is not None and sh >= 0.90, sh,
                           f">= 90 % of scale_src == quads images have sigma_rel (sigma_px / short_med) in "
                           f"[{s_lo}, {s_hi}]", "reported"))
    ta = det[(det["dom"] == "train_agc") & (det["n_modules"] >= arr_min)]
    to = det[(det["dom"] == "train_orig") & (det["n_modules"] >= arr_min)]
    tpd = det[det["dom"] == "test_pseudo"]
    tol = float(vc["amp_match_tol"])

    def _rel(a_df, b_df, c):
        a = float(a_df[c].median()) if len(a_df) else float("nan")
        b = float(b_df[c].median()) if len(b_df) else float("nan")
        rel = abs(a / b - 1.0) if b and math.isfinite(a) and math.isfinite(b) else float("nan")
        return a, b, rel
    # ch1 against the real pseudo-colour images; ch2 against the ORIGINALS of the same train images: the top-hat
    # P99 is set by the scene (module texture: test-gray arrays 39, train arrays 30, test pseudo 59), so only its
    # invariance under the simulated camera gain can be demanded of the normalisation. The comparison of ch2 with
    # the test-pseudo median is reported as a WARN ("ch2 content").
    a1, b1, r1 = _rel(ta, tpd, "ch1_p999")
    a2, b2, r2 = _rel(ta, to, "ch2_p99")
    a3, b3, r3 = _rel(ta, tpd, "ch2_p99")
    amp = {"ch1_p999": {"train_agc_array_p50": _f(a1), "test_pseudo_p50": _f(b1), "rel_diff": _f(r1)},
           "ch2_p99_gain_invariance": {"train_agc_array_p50": _f(a2), "train_orig_array_p50": _f(b2),
                                       "rel_diff": _f(r2)},
           "ch2_p99_content": {"train_agc_array_p50": _f(a3), "test_pseudo_p50": _f(b3), "rel_diff": _f(r3)}}
    amp_ok = all(math.isfinite(r) and r <= tol for r in (r1, r2))
    gates.append(_gate("channel amplitude match", "HARD", amp_ok,
                       {k: amp[k] for k in ("ch1_p999", "ch2_p99_gain_invariance")},
                       f"train agc copies with n_modules >= {arr_min}: median ch1_p999 within {tol:.0%} of the "
                       f"test-pseudo median AND median ch2_p99 within {tol:.0%} of the median of their gray originals",
                       "tune stage1.detrend.s_norm_* / stage1.agc"))
    gates.append(_gate("ch2 content", "WARN", math.isfinite(r3) and r3 <= tol, amp["ch2_p99_content"],
                       f"median ch2_p99 of those copies within {tol:.0%} of the test-pseudo median (scene texture, "
                       f"not gain)", "reported"))
    head = float(tpd["ch1_p999"].median()) if len(tpd) else float("nan")
    gates.append(_gate("ch1 head-room", "WARN", math.isfinite(head) and head >= float(vc["ch1_p999_min"]), _f(head),
                       f"test pseudo median ch1_p999 >= {vc['ch1_p999_min']}", "tune stage1.detrend.rise_scale"))
    # warm zone (D16): does the detrending remove the module-to-module level differences on real pseudo-colour?
    tep = te[te["domain"] == "IR_pseudo"]
    pct = tep.groupby("stem")["v3_p50"].rank(pct=True) if len(tep) else pd.Series(dtype=float)
    hit = (tep["f_anom_obb_v1"] >= 0.5) if len(tep) else pd.Series(dtype=bool)
    ratio = dom_stats.get("test_pseudo", {}).get("mm_std_ratio_p50")
    warm = {"mm_std_pre_p50": dom_stats.get("test_pseudo", {}).get("mm_std_pre_p50"),
            "mm_std_post_p50": dom_stats.get("test_pseudo", {}).get("mm_std_post_p50"),
            "mm_std_ratio_p50": ratio,
            "obb_hit_pct": _f(100.0 * pct[hit].mean()) if len(tep) and hit.any() else None,
            "n_obb_hit_modules": int(hit.sum()) if len(tep) else 0,
            "warm_ratio_max": float(vc["warm_ratio_max"]),
            "detrend_effective": bool(ratio is not None and ratio <= float(vc["warm_ratio_max"]))}
    gates.append(_gate("warm zone", "WARN", warm["detrend_effective"], ratio,
                       f"test pseudo median mm_std_post / mm_std_pre <= {vc['warm_ratio_max']}",
                       "reported in v2_full_report.md (D16): NO downstream rule assumes ch1 removed the warm zone"))

    # ---- 4. test-domain marginals and the bounded share of high levels
    feats = T3.FEATURE_COLS_V3 + ["v3_zmax", "v3_scale", "v3_p50", "v3_hot_frac", "v2_zknn", "v2_dself"]
    marg_src = {"train_orig": tr[tr["view"] == "orig"], "train_agc": tr[tr["view"] == "agc"],
                "test_gray": te[te["domain"] == "IR_gray"], "test_pseudo": tep}
    marg = {f: {dom: {"p50": _f(d[f].median()), "p90": _f(d[f].quantile(0.9)), "p99": _f(d[f].quantile(0.99))}
                for dom, d in marg_src.items() if len(d)} for f in feats}
    share = {}
    if len(tep):
        for name, split in (("IR_pseudo", "train"), ("IR_pseudo_test", "test")):
            lv = T3.ecdf_levels(tep, "IR_pseudo", split, ecdf)
            share[name] = {"u3_ge_0.95": _f((lv["u3"] >= 0.95).mean()), "u3_raw_ge_0.95": _f((lv["u3_raw"] >= 0.95).mean()),
                           "u_v2_ge_0.95": _f((lv["u_v2"] >= 0.95).mean()), "u3_ge_0.98": _f((lv["u3"] >= 0.98).mean())}
    teg = te[te["domain"] == "IR_gray"]
    if len(teg):
        lv = T3.ecdf_levels(teg, "IR_gray", "test", ecdf)
        share["IR_gray(test gray modules)"] = {"u3_ge_0.95": _f((lv["u3"] >= 0.95).mean()),
                                               "u3_raw_ge_0.95": _f((lv["u3_raw"] >= 0.95).mean()),
                                               "u_v2_ge_0.95": _f((lv["u_v2"] >= 0.95).mean()),
                                               "u3_ge_0.98": _f((lv["u3"] >= 0.98).mean())}

    # ---- 5. verdict + files
    hard_on = bool(vc.get("hard", True)) and not P.limit
    hard_failed = [g["gate"] for g in gates if g["level"] == "HARD" and not g["ok"]]
    warn_failed = [g["gate"] for g in gates if g["level"] == "WARN" and not g["ok"]]
    J = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "limit": P.limit, "inputs_hash": vhash,
         "definitions": {
             "v3_score": f"u3_raw = reference level of the mean ECDF level of {ecdf.get('level_cols')} in the "
                         f"view's reference (orig: IR_gray, agc: IR_pseudo); u3 = the level after the AUTO "
                         f"fallback; u3_d99 / u3_z95 / u3_hot = the levels of {ecdf.get('score_cols')}; u_v2 = "
                         f"reference level of the mean level of v2_dself, v2_zknn",
             "v2_score": "v1 thermal_v2.v2_score with the v2_dself / v2_zknn ECDF of the same reference",
             "auc": "module-level AUROC hotspot vs solar_panel",
             "exact": "share of hotspot images whose h top-scored modules are exactly the h hotspots (v1 'top-k')",
             "recall_at_k": "hotspots among the h top-scored modules of their image / hotspots",
             "topk_recall": f"hotspots among the max(h, {top_k}) top-scored modules of their image / hotspots "
                            f"(validate.top_k = {top_k}); the statistic of the AUTO and the target gates",
             "ties": "pessimistic (panels before hotspots)"},
         "views": views, "fallback": ecdf["fallback"], "fallback_detail": fb_detail,
         "share_v2_zknn_eq_0": zero, "agc_calibration": agc_cal, "test_marginals": marg,
         "test_share_high_level": share, "gates": gates, "hard_gates_enforced": hard_on,
         "hard_failed": hard_failed, "warn_failed": warn_failed,
         "verdict": "FAIL" if (hard_failed and hard_on) else ("WARN" if (warn_failed or hard_failed) else "PASS")}
    D = {"time": J["time"], "limit": P.limit, "inputs_hash": vhash, "domains": dom_stats, "amplitude_match": amp,
         "warm_zone_test_pseudo": warm, "detrend_effective": warm["detrend_effective"],
         "params": {k: c1["detrend"][k] for k in ("sigma_mult", "sigma_max_px", "rise_scale", "blob_scale",
                                                   "s_norm_min", "s_norm_max", "open_max_px", "gap_close_rel",
                                                   "tophat_rel")},
         "gates": [g for g in gates if g["gate"].startswith(("sigma", "channel", "ch1", "ch2", "warm"))]}
    e_out = dict(ecdf)
    e_out["fallback_time"] = J["time"]
    V.write_json(P.ecdf, e_out)
    V.write_json(P.det_json, D)
    V.write_json(P.val_json, J)
    write_md(P, J, D)
    _set_meta(P, validate_hash=vhash)
    REBUILT.append("validate")
    for g in gates:
        state = "ok" if g["ok"] else ("AUTO" if g["level"] == "AUTO" else "FAILED")
        log(f"[validate] {g['level']:<4} {g['gate']:<34} {state:<6} {json.dumps(g['value'], default=str)}")
    log(f"[validate] verdict {J['verdict']}; fallback {ecdf['fallback']}; -> {P.val_json}, {P.val_md}, {P.det_json}")
    return J


def _tbl(head: list, rows: list) -> str:
    def s(x):
        return "" if x is None else (f"{x:.4f}" if isinstance(x, float) else str(x))
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(s(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def write_md(P: Paths, J: dict, D: dict) -> None:
    L = ["# thermal_v3 / Stage-1 validation", "",
         f"Generated {J['time']} by `s1v2_thermal.py` (limit: {J['limit'] or 'none'}). Verdict: **{J['verdict']}**"
         f"{'' if J['hard_gates_enforced'] else ' (HARD gates not enforced)'}.", "",
         "Scores are evaluated on the train IR GT modules, `orig` = the gray originals (reference IR_gray), `agc` = "
         "the deterministic AGC + ironbow + JPEG copies (reference IR_pseudo).", ""]
    for k, v in J["definitions"].items():
        L.append(f"* `{k}`: {v}")
    L += ["", "## Gates (section 5.5)", "",
          _tbl(["gate", "level", "result", "value", "rule"],
               [[g["gate"], g["level"], "ok" if g["ok"] else ("-" if g["level"] == "AUTO" else "FAILED"),
                 json.dumps(g["value"], default=str), g["rule"]] for g in J["gates"]]), "",
          f"Fallback flags (`u3 = max(u3_raw, u_v2)`): `{json.dumps(J['fallback'])}`", ""]
    L += ["## thermal_v3 vs thermal_v2", ""]
    for view in ("orig", "agc"):
        L += [f"### view `{view}`", ""]
        rows = []
        for sub, r in J["views"][view].items():
            for sc in HEAD_SCORES:
                if sc in r:
                    m = r[sc]
                    rows.append([sub, r["n_img"], r["n_hot"], sc, m["auc"], m["exact"], m["recall_at_k"],
                                 m["topk_recall"]])
        L += [_tbl(["subset", "images", "hotspots", "score", "AUROC", "exact", "recall@h", "top-k recall"], rows), ""]
    L += ["### Single features (AUROC / top-k recall, subset ALL)", ""]
    rows = []
    for f in T3.FEATURE_COLS_V3:
        o, a = J["views"]["orig"]["ALL"][f], J["views"]["agc"]["ALL"][f]
        rows.append([f, o["auc"], o["topk_recall"], a["auc"], a["topk_recall"]])
    L += [_tbl(["feature", "orig AUROC", "orig top-k", "agc AUROC", "agc top-k"], rows), ""]
    z = J["share_v2_zknn_eq_0"]
    L += ["### Share of modules with `v2_zknn == 0` (the v2 saturation failure)", "",
          _tbl(["view", "hotspot", "solar_panel"], [[v, z[v]["hotspot"], z[v]["solar_panel"]] for v in z]), ""]
    L += ["## AGC calibration (eval copies vs the real pseudo-colour test images)", ""]
    ac = J["agc_calibration"]
    rows = []
    for name, b in ac.items():
        if name == "accept" or not b.get("n"):
            continue
        if name == "test_pseudo_real":
            rows.append([name, b["n"], None, b["iqr"]["p10"], b["iqr"]["p50"], b["iqr"]["p90"], None, None, None,
                         b["frac240_mean"], b["frac245_mean"], b["frac250_mean"]])
        else:
            rows.append([name, b["n"], b["iqr_pre_p50"], b["iqr_post"]["p10"], b["iqr_post"]["p50"],
                         b["iqr_post"]["p90"], b["k_p50"], b["k2_p50"], b["frac240_pre_mean"], b["frac240_mean"],
                         b["frac245_mean"], b["frac250_mean"]])
    L += [_tbl(["set", "n", "IQR pre p50", "IQR p10", "IQR p50", "IQR p90", "k p50", "k2 p50", "frac240 pre",
                "frac240", "frac245", "frac250"], rows), "", f"Accept ranges: `{json.dumps(ac['accept'])}`", ""]
    L += ["## Detrend channels per domain (`ir_detrend_validation.json`)", ""]
    rows = []
    for dom, b in D["domains"].items():
        if not b.get("n"):
            continue
        rows.append([dom, b["n"], b["sigma_rel"]["p50"], b["share_sigma_rel_in_range_quads"], b["share_sigma_at_max"],
                     b["share_scale_src_mask"], b["s_norm"]["p50"], b["ch1_p999"]["p10"], b["ch1_p999"]["p50"],
                     b["ch1_p999"]["p90"], b["ch2_p99"]["p50"], b["mm_std_pre_p50"], b["mm_std_post_p50"],
                     b["mm_std_ratio_p50"]])
    L += [_tbl(["domain", "n", "sigma_rel p50", "in range", "sigma at max", "mask scale", "s_norm p50",
                "ch1_p999 p10", "p50", "p90", "ch2_p99 p50", "mm_std pre", "mm_std post", "ratio p50"], rows), "",
          f"Amplitude match (train agc arrays vs test pseudo): `{json.dumps(D['amplitude_match'])}`", "",
          f"Warm zone on test pseudo (D16): `{json.dumps(D['warm_zone_test_pseudo'])}`", ""]
    L += ["## Test-domain marginals (median / P90 per module)", ""]
    rows = []
    for f, b in J["test_marginals"].items():
        r = [f]
        for dom in DOMAINS4:
            r += [b.get(dom, {}).get("p50"), b.get(dom, {}).get("p90")]
        rows.append(r)
    L += [_tbl(["feature"] + [f"{d} {q}" for d in DOMAINS4 for q in ("p50", "p90")], rows), "",
          "## Share of test modules at a high level", "",
          _tbl(["reference", "u3 >= 0.95", "u3_raw >= 0.95", "u_v2 >= 0.95", "u3 >= 0.98"],
               [[k, v["u3_ge_0.95"], v["u3_raw_ge_0.95"], v["u_v2_ge_0.95"], v["u3_ge_0.98"]]
                for k, v in J["test_share_high_level"].items()]), "",
          "`IR_pseudo` = the simulated (AGC copy) reference applied to the real pseudo-colour test modules; "
          "`IR_pseudo_test` = their own distribution (the one Stage 5 uses), where the share is bounded by "
          "construction.", ""]
    V.guard_write(P.val_md)
    C._atomic_write_text(P.val_md, "\n".join(L))


# ----------------------------------------------------------------------------- visualisation
def _label(img: np.ndarray, text: str) -> np.ndarray:
    cv2.rectangle(img, (0, 0), (img.shape[1], 18), (0, 0, 0), -1)
    cv2.putText(img, text, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def _g3(ch: np.ndarray) -> np.ndarray:
    return np.repeat(ch[..., None], 3, axis=2).copy()


def _vis_work(task) -> str:
    split, stem, hot_polys, img_root, out_dir = task
    img_root = Path(img_root) if img_root else None
    raw = C.read_rgb(C.raw_path(split, "IR", stem))
    for p in hot_polys:
        cv2.polylines(raw, [np.round(np.asarray(p)).astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 1)
    v1p = V.V1_CACHE / "ir_thermal_norm" / split / f"{stem}.png"    # explicit path (R6: no v1 norm_path / load_norm)
    v1 = _imread(v1p, cv2.IMREAD_COLOR, "v1 ir_thermal_norm")       # stored BGR of (ch0, ch1, ch2): [..., 1] = ch1
    rows = []
    for view in (("orig", "agc") if split == "train" else ("orig",)):
        d3 = _imread(S1C.cache_path(V.view_kind("detrend3", view), split, stem, img_root), cv2.IMREAD_COLOR,
                     "ir_detrend3")                                  # cv2 order [ch2, ch1, ch0]
        if view == "orig":
            first, second = raw, _g3(v1[..., 1])
            names = [f"{stem} raw" + (" (GT hotspots green)" if hot_polys else ""), "v1 ir_thermal_norm ch1"]
        else:
            bgr = _imread(S1C.cache_path("agc_rgb", split, stem, img_root), cv2.IMREAD_COLOR, "AGC copy JPEG")
            g = _imread(S1C.cache_path("agc_gray", split, stem, img_root), cv2.IMREAD_GRAYSCALE, "AGC copy gray")
            first, second = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), _g3(g)
            names = [f"{stem} AGC copy (pseudo-colour JPEG)", "AGC copy inverted gray"]
        tiles = [first, second, _g3(d3[..., 2]), _g3(d3[..., 1]), _g3(d3[..., 0])]
        names += [f"detrend3 ch0 gray ({view})", f"detrend3 ch1 rise ({view})", f"detrend3 ch2 blob ({view})"]
        rows.append(np.concatenate([_label(np.ascontiguousarray(t), n) for t, n in zip(tiles, names)], axis=1))
    out = Path(out_dir) / f"{stem}.jpg"
    V.imwrite(out, np.concatenate(rows, axis=0), quality=92)
    return str(out)


def vis_stems(limit: int) -> list:
    """[(split, stem)]: stage1.vis_stems_test + vis_n_random train stems (seeded; half of them hotspot images, at
    least a quarter array images when available)."""
    c = V.cfg()
    te_all = set(S1C.stems_of("test", limit))
    out = [("test", s) for s in c["stage1"]["vis_stems_test"] if s in te_all]
    tr = S1C.stems_of("train", limit)
    gt = C.load_gt("IR")
    n = min(int(c["stage1"]["vis_n_random"]), len(tr))
    rng = np.random.default_rng([int(c["seed"]), 101])
    hot = [s for s in tr if any(o["label"] == "hotspot" for o in gt[C.key_of("train", "IR", s)])]
    arr = [s for s in hot if len(gt[C.key_of("train", "IR", s)]) >= int(c["stage1"]["validate"]["array_min_modules"])]
    pick: list = []
    for pool_, k in ((arr, n // 4), (hot, n // 2), (tr, n)):
        cand = [s for s in pool_ if s not in pick]
        need = max(0, min(k - len(pick), len(cand)))
        pick += [cand[i] for i in rng.permutation(len(cand))[:need]]
    return out + [("train", s) for s in sorted(pick)]


def step_vis(P: Paths, workers: int, vhash: str) -> int:
    todo = vis_stems(P.limit)
    names = {f"{s}.jpg" for _, s in todo}
    have = {p.name for p in P.vis.glob("*.jpg")} if P.vis.is_dir() else set()
    if names <= have and _meta(P).get("vis_hash") == vhash:
        log(f"[vis] {len(names)} images exist for the current caches -> skip")
        return len(names)
    for n in sorted(have - names):
        _unlink(P.vis / n)
    gt = C.load_gt("IR")
    img_root = str(P.img_root) if P.img_root else None
    tasks = []
    for sp, s in todo:
        hp = [o["points"] for o in gt[C.key_of("train", "IR", s)] if o["label"] == "hotspot" and len(o["points"]) >= 3] \
            if sp == "train" else []
        tasks.append((sp, s, hp, img_root, str(P.vis)))
    with V.pool(min(workers, max(len(tasks), 1))) as pool:
        res = pool.map(_vis_work, tasks)
    _set_meta(P, vis_hash=vhash)
    REBUILT.append("vis")
    log(f"[vis] {len(res)} images -> {P.vis}")
    return len(res)


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--workers", type=int, default=None, help="default: stage1.workers of v2.yaml")
    ap.add_argument("--limit", type=int, default=0, help="smoke of the code path on the s1v2_cache.py --limit N tree")
    a = ap.parse_args()
    steps = [s for s in a.steps.split(",") if s]
    bad = [s for s in steps if s not in STEPS]
    if bad or not steps or a.limit < 0:
        ap.error(f"unknown step(s) {bad} (steps: {STEPS}); --limit must be >= 0")
    S1C.require_main_tree("s1v2_thermal.py", a.limit)
    workers = a.workers or int(V.cfg()["stage1"].get("workers", 16))
    workers = max(1, min(workers, os.cpu_count() or 1))
    P = Paths(a.limit)
    t0 = time.time()
    # ---- the S1_cache products must be complete and built with the current parameters
    dp = S1C.done_path(a.limit)
    hint = f"python src/s1v2_cache.py{f' --limit {a.limit}' if a.limit else ''}"
    if not dp.exists():
        print(f"s1v2_thermal: {dp} missing - the IR caches are not complete; run `{hint}` first (step S1_cache)",
              file=sys.stderr)
        return 2
    done = V.read_json(dp)
    cur = S1C.params_hash()
    if done.get("params_hash") != cur or int(done.get("limit", 0)) != int(a.limit):
        print(f"s1v2_thermal: the IR caches were built with other parameters / another --limit "
              f"({done.get('params_hash')} limit {done.get('limit')} vs {cur} limit {a.limit}); re-run `{hint}`",
              file=sys.stderr)
        return 2
    fhash = feature_hash(cur)
    vhash = _hash(fhash, V.cfg()["stage1"]["validate"], V.cfg()["stage1"]["agc"]["accept"],
                  Path(__file__).read_bytes())
    tr = te = ecdf = None
    if "features" in steps:
        tr, te = step_features(P, workers, fhash)
    if "ecdf" in steps or "validate" in steps:
        if tr is None:
            if _meta(P).get("features_hash") != fhash:
                print("s1v2_thermal: the thermal_v3 tables are missing or stale; run the `features` step first",
                      file=sys.stderr)
                return 2
            tr, te = V.load_df(P.gt), V.load_df(P.test)
    if "ecdf" in steps:
        ecdf = step_ecdf(P, tr, te, fhash)
    J = None
    if "validate" in steps:
        if ecdf is None:
            if not P.ecdf.exists() or _meta(P).get("ecdf_hash") != fhash:
                print("s1v2_thermal: thermal_v3_ecdf.json is missing or stale; run the `ecdf` step first",
                      file=sys.stderr)
                return 2
            ecdf = V.read_json(P.ecdf)
        if P.val_json.exists() and P.det_json.exists() and P.val_md.exists() \
                and _meta(P).get("validate_hash") == vhash:
            J = V.read_json(P.val_json)
            log(f"[validate] {P.val_json.name} exists for the current inputs -> skip (verdict {J['verdict']})")
        else:
            with V.timed("S1_thermal/validate"):
                J = step_validate(P, tr, te, ecdf, workers, vhash)
    if "vis" in steps:
        step_vis(P, workers, _hash(cur))
    # ---- stage flag: full run, every product present, validation current, no HARD gate failed
    flag = S1C.stage_flag()
    if J is None and P.val_json.exists() and _meta(P).get("validate_hash") == vhash:
        J = V.read_json(P.val_json)
    failed = bool(J and J["hard_failed"] and J["hard_gates_enforced"])
    if a.limit:
        log(f"--limit run finished in {time.time() - t0:.0f}s (products under {S1C.limit_root()}; no stage flag)")
        return 0
    if failed:
        _unlink(flag)
        print(f"s1v2_thermal: HARD gate(s) failed: {J['hard_failed']} - see {P.val_json} / {P.val_md}; tune "
              f"configs/v2.yaml (stage1.agc / stage1.detrend) and run `bash src/run_v2.sh --only 1 --force`. "
              f"{STAGE}.DONE is NOT written.", file=sys.stderr)
        return 3
    products = [P.gt, P.test, P.ecdf, P.val_json, P.val_md, P.det_json]
    missing = [str(p) for p in products if not p.exists()]
    n_vis = len(list(P.vis.glob("*.jpg"))) if P.vis.is_dir() else 0
    if J is None or missing or n_vis == 0:
        _unlink(flag)
        log(f"{STAGE} not marked: validation not current or products missing "
            f"({missing[:3] or ('no vis images' if n_vis == 0 else 'validation stale')}); run the remaining steps")
        return 0
    if flag.exists() and not REBUILT:
        log(f"{STAGE} already marked ({flag}); every product is current, nothing rebuilt")
        return 0
    V.mark_done(STAGE, {"sec": round(time.time() - t0, 1), "steps": steps, "rebuilt": list(REBUILT),
                        "verdict": J["verdict"],
                        "fallback": J["fallback"], "warn_failed": J["warn_failed"], "cache": done,
                        "inputs_hash": vhash})
    log(f"{STAGE}.DONE written ({flag}); verdict {J['verdict']}; total {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
