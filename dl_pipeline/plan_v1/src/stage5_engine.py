# -*- coding: utf-8 -*-
"""Stage 5 shared engine: table loading/merging, text-score lookup tables, a sharded multi-process evaluator
with per-modality result caching, and exact metric aggregation (== fastscore.aggregate / fastscore.f1_text).

Used by stage5_search.py (OOF calibration), stage5_submit.py (test inference) and stage5_report.py.

Why sharded workers: decide() needs each image's mask components; every worker owns a fixed shard of images
and keeps their `MaskInfo` in memory, so one evaluation = one small message per worker.
Why per-modality caching: EO parameters only change EO images and IR parameters only IR images, while the
metric needs only additive per-image sufficient statistics (TIoU sums per class, text score sums/counts per
hidden cause) -> results are cached per (modality, resolved-params) and recombined freely.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import traceback
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

import common
import fastscore
import reasonbank as rb
import stage5_decide as D
import thermal_v2 as TV

CLASSES = fastscore.CLASSES                       # solar_panel, hotspot, crack
V2_COLS = tuple(TV.FEATURE_COLS_IR) + tuple(TV.FEATURE_COLS_EO)   # Stage-3 contract extension (SCHEMAS.md)
# Text-score "truths" (Stage 4 / stage4_mbr.py convention): the hidden references of a cause are unknown, so the
# per-sentence s is evaluated as S (refs == train sentences of the cause), S_loo (nearest ref absent), blend
# (lam*S + (1-lam)*S_loo, lam = Stage 4's choice) and sub (refs == a random half of the members; F1_TEXT averaged
# over draws).  Composite objectives: mean3 = mean F1_TEXT over {S, sub, S_loo} (what Stage 4 maximised),
# min3 = worst of the three.
BASE_COLS = ("exact", "robust", "blend")
VARIANTS = ("exact", "robust", "blend", "sub", "mean3", "min3")
NORMAL_GROUPS = tuple(f"G{i:02d}" for i in range(5, 13))

S5_DEFAULTS = {
    "search_iters": 400,          # total TPE trials (split over search_rounds x 2 modality blocks)
    "workers": 20,
    "text_score": None,           # exact|robust|blend|sub|mean3|min3; None -> Stage 4's criterion (mean_f1 -> mean3)
    "text_blend": None,           # lam of 'blend'; None -> Stage 4's chosen lam (mbr_params.json), else 0.5
    "search_rounds": 2,
    "refine_passes": 1,           # coordinate-descent passes after TPE
    "select_tol": 0.003,          # robust selection: candidates within this objective of the best
    "top_k_robust": 12,
    "n_subsets": 20,
    "subset_frac": 0.5,
    "cons_max_loss": 0.02,        # conservative: <= 2 % relative objective loss
    "cliff_max_loss": 0.02,
    "cliff_min_per_cause": 3,     # cliff_safe reason rewrite: target #emitted anomalies per cause (kept only if it
                                  # lowers neither the OOF objective nor the subset p10 - stage5_search.step_variants)
    "cliff_min_p": 0.2,           # ... and only anomalies with p(cause) >= this may be rewritten to that cause
    "t_anom_step": 0.02,
    "t_anom_span": 0.4,
    "cache_entries": 600,
    # 末端亮點 v2 (PLAN 策略 1.2 / 5.4)
    "v2_fallback": True,          # compute thermal_v2 columns here when crop_cls_probs lacks them (CPU, cached)
    "v2_ref_pseudo": "rt",        # ECDF reference of pseudo-colour test IR: rt (simulated round trip of train GT,
                                  # cache/thermal_v2_train_gt_rt.parquet) | gray (no domain adaptation; ablation only)
    "v2_grid": {"u_zknn": [0.98, 0.99, 0.995, 0.998, 0.999],          # rescue grid (ECDF levels / rank / prob floor)
                "u_dself": [0.0, 0.9, 0.98, 0.99, 0.995, 0.998],
                "rank_max": [1, 3, 0],
                "min_anom": [0.0, 0.1, 0.25]},
    "v2_primary_checks": 12,      # best-objective rescue settings checked for subset-p10 improvement (primary)
}
V2_RARE = (("hotspot_1", ("G01",)), ("hotspot_2", None), ("hotspot_3", None))   # rare hotspot clusters (G01-type)


def s5() -> dict:
    return {**S5_DEFAULTS, **(common.cfg().get("stage5") or {})}


def stage4_mbr_settings() -> dict:
    """What Stage 4 optimised (stage4_mbr.py): lam / beta / cause_weights / pool / criterion from
    checkpoints/vlm_reason/mbr_params.json (written by a finished Stage 4), sub-draw settings + criterion + pool
    from stage4_common.s4()['mbr'] (same defaults as stage4_mbr.Evaluator when Stage 4 code is unavailable).
    lam None = Stage 4 has not run (callers fall back to stage5.text_blend or 0.5 for the reported 'blend' column
    and to plain S for MBR selections)."""
    out = {"lam": None, "beta": None, "cause_weights": None, "pool": "all", "criterion": None,
           "sub_frac": 0.5, "sub_draws": 20, "source": "defaults"}
    try:
        import stage4_common as S4
        m = S4.s4().get("mbr", {})
        out.update(sub_frac=float(m.get("sub_frac", 0.5)), sub_draws=int(m.get("sub_draws", 20)),
                   criterion=m.get("criterion"), pool=m.get("pool", "all"), source="stage4_common")
    except Exception as e:                                # stage 4 code missing / broken: keep the defaults
        out["stage4_common_error"] = repr(e)
    p = common.CKPT / "vlm_reason" / "mbr_params.json"
    if p.exists():
        d = common.read_json(p)
        out.update(lam=d.get("lam"), beta=d.get("beta"), cause_weights=d.get("cause_weights") or None,
                   pool=d.get("pool", out["pool"]), criterion=d.get("criterion", out["criterion"]), source=str(p))
    return out


def text_variant() -> str:
    """Objective text scoring: stage5.text_score, else Stage 4's criterion (mean_f1 -> mean3, min_raw -> min3)."""
    v = s5().get("text_score")
    if not v:
        v = "min3" if stage4_mbr_settings().get("criterion") == "min_raw" else "mean3"
    if v not in VARIANTS:
        raise ValueError(f"text_score must be one of {VARIANTS}, got {v!r}")
    return v


# ----------------------------------------------------------------------------- stems / keys
def smoke_n() -> int:
    return int(common.cfg().get("smoke_fold_stems", 40))


def _pipeline_smoke() -> bool:
    """SMOKE inside the integrated pipeline (run_v1.sh): Stage 2's pipeline-wide smoke lists (the images that carry
    real upstream rows).  AICUP_S5_OWN_SMOKE=1 restores the stand-alone selection used with stage5_smoke_fake.py."""
    return common.SMOKE and os.environ.get("AICUP_S5_OWN_SMOKE", "0") != "1"


def train_stems(folds) -> list:
    """Validation stems of the given folds (SMOKE: Stage 2's smoke val list of each fold)."""
    if _pipeline_smoke():
        import stage2_data as D2
        return sorted(set().union(*(set(D2.smoke_lists(f)["val"]) for f in folds)))
    fo = common.fold_of()
    out = []
    for f in folds:
        st = sorted(s for s, ff in fo.items() if ff == f)
        out += st[: smoke_n()] if common.SMOKE else st
    return sorted(out)


def test_stems() -> list:
    if _pipeline_smoke():
        import stage2_data as D2
        return D2.smoke_lists(0)["test"]
    st = list(common.stems("test"))
    return st[: 2 * smoke_n()] if common.SMOKE else st


def keys_for(split: str, stems) -> list:
    return [common.key_of(split, m, s) for s in stems for m in common.MODS]


# ----------------------------------------------------------------------------- tables
def table_paths(split: str) -> dict:
    base = common.OOF if split == "train" else common.TEST_PREDS
    return {"cand": base / "candidates.parquet", "cls": base / "crop_cls_probs.parquet",
            "rsn": base / "reason_mbr.parquet"}


def merge_tables(cand, cls=None, rsn=None):
    """Candidates + Stage-3 (p_anom*, cls_cause_probs, thermal_v2 feature columns) + Stage-4 (rsn_reason,
    rsn_cause_probs, ...) on (key, cand_id)."""
    cand = cand.drop_duplicates(["key", "cand_id"]).reset_index(drop=True)
    if cls is not None and len(cls):
        c = cls[cls["source"] == "cand"] if "source" in cls.columns else cls
        want = ["p_anom", "p_anom_convnext", "p_anom_swin", "cause_probs"] + list(V2_COLS)
        cols = ["key", "cand_id"] + [x for x in want if x in c.columns]
        c = c[cols].rename(columns={"cause_probs": "cls_cause_probs"}).drop_duplicates(["key", "cand_id"])
        cand = cand.drop(columns=[x for x in c.columns if x in cand.columns and x not in ("key", "cand_id")])
        cand = cand.merge(c, on=["key", "cand_id"], how="left")
    if rsn is not None and len(rsn):
        r = rsn[rsn["source"] == "cand"] if "source" in rsn.columns else rsn
        ren = {"reason": "rsn_reason", "cause_probs": "rsn_cause_probs", "exp_score": "rsn_exp",
               "argmax_cause": "rsn_argmax"}
        cols = ["key", "cand_id"] + [x for x in ren if x in r.columns]
        r = r[cols].rename(columns=ren).drop_duplicates(["key", "cand_id"])
        cand = cand.merge(r, on=["key", "cand_id"], how="left")
    return cand


def load_split(split: str, keys=None, workers: int | None = None):
    """-> (merged DataFrame restricted to keys, info dict). Raises if candidates.parquet is missing.
    Also guarantees the 末端亮點 v2 columns of IR candidates (Stage-3 table, else the CPU fallback of ensure_v2) and
    adds their domain-aware ECDF levels (add_v2_levels)."""
    import pandas as pd
    P = table_paths(split)
    if not P["cand"].exists():
        raise FileNotFoundError(f"{P['cand']} missing (Stage 2 not run?)")
    cand = common.load_df(P["cand"])
    if keys is not None:
        cand = cand[cand["key"].isin(set(keys))]
    info = {"candidates": str(P["cand"]), "n_cand": int(len(cand)), "n_keys_with_cand": int(cand["key"].nunique())}
    cls = rsn = None
    for nm in ("cls", "rsn"):
        if P[nm].exists():
            t = common.load_df(P[nm])
            if keys is not None:
                t = t[t["key"].isin(set(keys))]
            info[f"n_{nm}_rows"] = int(len(t))
            if nm == "cls":
                cls = t
            else:
                rsn = t
        else:
            info[f"n_{nm}_rows"] = None
    df = merge_tables(cand, cls, rsn)
    info["has_cls"] = bool("p_anom" in df.columns and df["p_anom"].notna().any())
    info["has_cls_causes"] = bool("cls_cause_probs" in df.columns and df["cls_cause_probs"].notna().any())
    info["has_rsn"] = bool("rsn_reason" in df.columns and df["rsn_reason"].notna().any())
    info["has_gt_cols"] = bool({"gt_iou", "gt_label"} <= set(df.columns))
    if info["has_cls"]:
        info["cls_coverage"] = float(df["p_anom"].notna().mean())
    info["has_cls_arch"] = bool({"p_anom_convnext", "p_anom_swin"} <= set(df.columns)
                                and df["p_anom_convnext"].notna().any() and df["p_anom_swin"].notna().any())
    if info["has_rsn"]:
        info["rsn_coverage"] = float(df["rsn_reason"].notna().mean())
    df = df if isinstance(df, pd.DataFrame) else pd.DataFrame(df)
    df, v2info = ensure_v2(df, split, workers)
    info.update(v2info)
    df, lvinfo = add_v2_levels(df)
    info.update(lvinfo)
    return df, info


# ----------------------------------------------------------------------------- 末端亮點 v2 (thermal_v2)
# De-duplicated neighbour set for candidate features (thermal_v2: the k-NN / global z's are relative to the quads
# passed in, so overlapping raw boxes must not be each other's neighbours).
V2_NMS = {"nms": True, "t_nms": 0.5, "t_contain": 0.8, "union_cover": False, "t_union": 1.0}


def _v2_image_job(args):
    """One image -> (key, cand_ids, feature matrix over V2_COLS).  Neighbour statistics are computed on the
    de-duplicated foreground candidate set (greedy polygon NMS by consensus, mask_frac >= 0.5); candidates that the
    NMS suppressed (duplicates / background boxes) get their row from a second pass over all candidates of the image
    (robust medians over k = 9 neighbours tolerate the near-copies).  Other-modality columns are 0.0 (contract)."""
    import cv2
    cv2.setNumThreads(1)
    key, mod, cids, quads, order_score, mfrac = args
    split, _, stem = common.parse_key(key)
    own = list(TV.FEATURE_COLS_IR if mod == "IR" else TV.FEATURE_COLS_EO)
    out = np.zeros((len(quads), len(V2_COLS)))
    ci = [V2_COLS.index(c) for c in own]
    if not len(quads):
        return key, cids, out
    img = TV.load_image(split, mod, stem)
    Q = np.asarray(quads, dtype=np.float64)
    fg = np.flatnonzero(np.asarray(mfrac) >= 0.5)
    order = fg[np.argsort(-np.asarray(order_score)[fg], kind="stable")]
    kept = order[D._nms(Q[order], D._quad_area(Q[order]), V2_NMS)] if len(order) else np.zeros(0, dtype=np.int64)
    vals = np.full((len(Q), len(own)), np.nan)
    if len(kept):
        vals[kept] = TV.features_for_image(split, mod, stem, Q[kept], image=img)[own].to_numpy(np.float64)
    rest = np.setdiff1d(np.arange(len(Q)), kept)
    if len(rest):
        vals[rest] = TV.features_for_image(split, mod, stem, Q, image=img)[own].to_numpy(np.float64)[rest]
    out[:, ci] = vals
    return key, cids, out


def v2_features_for_table(cand_df, mods=("IR",), workers: int = 8):
    """thermal_v2 feature columns (V2_COLS) for Stage-2 candidates of the given modalities (CPU, spawn pool).
    -> DataFrame[key, cand_id, *V2_COLS].  Used as the Stage-5 fallback when crop_cls_probs lacks them and by the
    smoke fake to write contract-conform crop_cls_probs."""
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    jobs = []
    for key, g in cand_df[cand_df["mod"].isin(mods)].groupby("key", sort=True):
        quads = [D._as_quad(p) for p in g["poly"].tolist()]
        fmax = np.fmax(g.get("f_max_panel", pd.Series(0.0, index=g.index)).to_numpy(np.float64, na_value=0.0),
                       g.get("f_max_anom", pd.Series(0.0, index=g.index)).to_numpy(np.float64, na_value=0.0))
        vote = g["f_vote"].to_numpy(np.float64, na_value=0.0) if "f_vote" in g.columns else np.zeros(len(g))
        mf = g["mask_frac"].to_numpy(np.float64, na_value=1.0) if "mask_frac" in g.columns else np.ones(len(g))
        jobs.append((key, common.parse_key(key)[1], g["cand_id"].to_numpy(np.int64), quads,
                     np.nan_to_num(vote) + np.nan_to_num(fmax), mf))
    rows = []
    if workers > 1 and len(jobs) > 4:
        with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=get_context("spawn")) as ex:
            res = list(ex.map(_v2_image_job, jobs, chunksize=max(1, len(jobs) // (4 * workers))))
    else:
        res = [_v2_image_job(j) for j in jobs]
    for key, cids, out in res:
        d = pd.DataFrame(out, columns=list(V2_COLS))
        d.insert(0, "cand_id", cids)
        d.insert(0, "key", key)
        rows.append(d)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["key", "cand_id", *V2_COLS])


def ensure_v2(df, split: str, workers: int | None = None):
    """Make sure IR candidates carry the thermal_v2 IR columns.  Source = Stage 3 (crop_cls_probs, contract
    extension); IR images whose candidates lack them are computed here (stage5.v2_fallback, cached in
    cache/scratch/stage5/v2_fallback_{split}.parquet keyed by the candidates table)."""
    cols = list(TV.FEATURE_COLS_IR)
    ir = (df["mod"] == "IR").to_numpy()
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
    have = df[["v2_dself", "v2_zknn"]].notna().all(axis=1).to_numpy()
    n_ir = int(ir.sum())
    info = {"v2_rows_ir": n_ir, "v2_from_stage3": int((have & ir).sum()), "v2_from_fallback": 0}
    miss_keys = sorted(set(df.loc[ir & ~have, "key"]))
    if miss_keys and s5().get("v2_fallback", True):
        P = table_paths(split)["cand"]
        cache = common.SCRATCH / "stage5" / f"v2_fallback_{split}.parquet"
        fp = f"{P}:{P.stat().st_mtime_ns}:{json_hash(miss_keys)}"
        fb = None
        if cache.exists() and cache.with_suffix(".json").exists() and \
                common.read_json(cache.with_suffix(".json")).get("fingerprint") == fp:
            fb = common.load_df(cache)
        if fb is None:
            with common.timed(f"stage5/v2_fallback/{split} ({len(miss_keys)} IR images)"):
                fb = v2_features_for_table(df[df["key"].isin(set(miss_keys))], ("IR",),
                                           int(workers or s5()["workers"]))
            cache.parent.mkdir(parents=True, exist_ok=True)
            common.save_df(fb, cache)
            common.write_json(cache.with_suffix(".json"), {"fingerprint": fp, "n_keys": len(miss_keys)})
        m = df[["key", "cand_id"]].merge(fb[["key", "cand_id"] + cols], on=["key", "cand_id"], how="left")
        fill = ir & ~have
        for c in cols:
            df.loc[fill, c] = m.loc[fill, c].to_numpy()
        info["v2_from_fallback"] = int((fill & df[["v2_dself", "v2_zknn"]].notna().all(axis=1).to_numpy()).sum())
        info["v2_fallback_images"] = len(miss_keys)
    ok = df[["v2_dself", "v2_zknn"]].notna().all(axis=1).to_numpy() & ir
    info["v2_coverage_ir"] = float(ok.sum() / n_ir) if n_ir else None
    info["v2_source"] = ("none" if not ok.any() else "stage3" if info["v2_from_fallback"] == 0
                         else "stage5_fallback" if info["v2_from_stage3"] == 0 else "stage3+stage5_fallback")
    info["has_v2"] = bool(ok.any())
    return df, info


@lru_cache(maxsize=1)
def ir_pseudo_keys() -> frozenset:
    """Keys of pseudo-colour IR images (stage 1 cache/ir_palette_info.json; all train IR are gray)."""
    p = common.CACHE / "ir_palette_info.json"
    if not p.exists():
        return frozenset()
    return frozenset(k for k, v in common.read_json(p).items() if isinstance(v, dict) and v.get("pseudo"))


@lru_cache(maxsize=4)
def v2_references(pseudo_ref: str = "rt") -> dict | None:
    """Label-free reference ECDFs of (v2_dself, v2_zknn) per IR domain: 'gray' = all train IR GT modules
    (cache/thermal_v2_ecdf.json), 'pseudo' = the same modules after the simulated ironbow + AGC + JPEG round trip
    (cache/thermal_v2_train_gt_rt.parquet) - the measured pseudo-colour inflation (panel dself x1.56) makes absolute
    gray-domain thresholds invalid on the 200 pseudo-colour test IR; ECDF levels per domain are comparable."""
    import pandas as pd
    try:
        gray = TV.load_ecdf()
    except FileNotFoundError:
        p = common.CACHE / "thermal_v2_train_gt.parquet"
        if not p.exists():
            return None
        t = pd.read_parquet(p, columns=["mod", *TV.ECDF_COLS])
        gray = TV.build_ecdf(t[t["mod"] == "IR"])
    out = {"gray": gray, "pseudo": gray, "pseudo_ref": "gray"}
    rt = common.CACHE / "thermal_v2_train_gt_rt.parquet"
    if pseudo_ref == "rt" and rt.exists():
        out["pseudo"] = TV.build_ecdf(pd.read_parquet(rt, columns=list(TV.ECDF_COLS)))
        out["pseudo_ref"] = "rt"
    return out


def v2_levels(dself, zknn, pseudo, refs: dict):
    """(u_dself, u_zknn) ECDF levels of arrays, each element under its own domain reference."""
    dself, zknn = np.asarray(dself, dtype=np.float64), np.asarray(zknn, dtype=np.float64)
    pseudo = np.asarray(pseudo, dtype=bool)
    ud, uz = np.full(len(dself), np.nan), np.full(len(dself), np.nan)
    for dom, m in (("gray", ~pseudo), ("pseudo", pseudo)):
        m = m & np.isfinite(dself) & np.isfinite(zknn)
        if m.any():
            ud[m] = TV.ecdf_transform(dself[m], refs[dom]["v2_dself"])
            uz[m] = TV.ecdf_transform(zknn[m], refs[dom]["v2_zknn"])
    return ud, uz


def add_v2_levels(df):
    """v2_u_dself / v2_u_zknn (domain ECDF levels, IR rows only) + v2_domain ('gray' | 'pseudo')."""
    ir = (df["mod"] == "IR").to_numpy()
    pk = ir_pseudo_keys()
    pseudo = df["key"].isin(pk).to_numpy() & ir
    refs = v2_references(str(s5().get("v2_ref_pseudo") or "rt"))
    ud, uz = np.full(len(df), np.nan), np.full(len(df), np.nan)
    if refs is not None and "v2_dself" in df.columns:
        ud, uz = v2_levels(df["v2_dself"], df["v2_zknn"], pseudo, refs)
        ud[~ir], uz[~ir] = np.nan, np.nan
    df["v2_u_dself"], df["v2_u_zknn"] = ud, uz
    df["v2_domain"] = np.where(ir, np.where(pseudo, "pseudo", "gray"), None)
    keys_ir = set(df.loc[ir, "key"])
    return df, {"v2_ref_pseudo": (refs or {}).get("pseudo_ref"), "v2_has_refs": refs is not None,
                "n_ir_keys_pseudo": len(keys_ir & pk), "n_ir_keys": len(keys_ir)}


def cands_by_key(df) -> dict:
    """{key: stage5_decide.Cands} (parsed once).  Train (OOF) images carry their fold so that decide() scores them
    with the cross-fitted 'learned' models (params['lr'][mod]['by_fold']); test images keep fold -1."""
    out = {}
    fo = common.fold_of()
    for key, g in df.groupby("key", sort=True):
        split, mod, stem = common.parse_key(key)
        c = D.prepare_candidates(g, mod)
        if split == "train":
            c.fold = int(fo.get(stem, -1))
        out[key] = c
    return out


# ----------------------------------------------------------------------------- text scores
def sub_draw_members(frac: float, n: int, seed: int) -> list:
    """Random-half reference subsets, identical RNG consumption to stage4_mbr.Evaluator._sub_draws:
    [ {cluster_id: member sentence indices} per draw ]."""
    b = rb.load_bank()
    rng = np.random.default_rng(seed)
    sc = np.array(b["sent_cluster"])
    out = []
    for _ in range(int(n)):
        d = {}
        for c in b["cluster_ids"]:
            mem = np.flatnonzero(sc == c)
            d[c] = rng.choice(mem, size=max(1, int(round(frac * len(mem)))), replace=False)
        out.append(d)
    return out


def build_text_tables(extra_reasons=(), blend: float | None = None, sub_frac: float = 0.5, sub_draws: int = 20,
                      seed: int = 2026):
    """-> (tabs, cause_ids, meta). tabs = {column: {sentence: np.array over bank cluster_ids}} with columns
    exact / robust / blend / sub_0..sub_{D-1}, for every bank candidate + extra sentences (Stage-4 outputs not in
    the bank are scored live on CPU - never on the shared GPU)."""
    b = rb.load_bank()
    lam = 0.5 if blend is None else float(blend)
    cids = list(b["cluster_ids"])
    draws = sub_draw_members(sub_frac, sub_draws, seed)
    names = list(BASE_COLS) + [f"sub_{d}" for d in range(len(draws))]
    tabs = {v: {} for v in names}

    def put(sent, S_row, SL_row, BS_row):
        tabs["exact"][sent], tabs["robust"][sent] = S_row, SL_row
        tabs["blend"][sent] = lam * S_row + (1 - lam) * SL_row
        for d, mem in enumerate(draws):
            tabs[f"sub_{d}"][sent] = np.array([BS_row[mem[c]].max() for c in cids])

    for i, s_ in enumerate(b["candidates"]):
        put(s_.strip(), b["S"][i], b["S_loo"][i], b["BS"][i])
    unknown = sorted({r.strip() for r in extra_reasons if isinstance(r, str) and r.strip()} - set(tabs["exact"]))
    if unknown:
        print(f"[stage5] scoring {len(unknown)} non-bank reason sentences with BERTScore on CPU", flush=True)
        rb.get_scorer(device="cpu")
        BSu = rb.bertscore_matrix(unknown, b["sentences"])
        sc = np.array(b["sent_cluster"])
        for r, row in zip(unknown, BSu):
            S_row, SL_row = np.zeros(len(cids)), np.zeros(len(cids))
            for k, c in enumerate(cids):
                v = np.sort(row[sc == c])
                S_row[k], SL_row[k] = v[-1], (v[-2] if len(v) > 1 else 0.0)   # == reasonbank.make_sent_score
            put(r, S_row, SL_row, row)
    meta = {"lam": lam, "sub_frac": sub_frac, "sub_draws": len(draws), "seed": seed, "columns": len(names),
            "n_non_bank_reasons": len(unknown)}
    return tabs, cids, meta


def sent_score_fn(tabs: dict, cause_ids: list, column: str):
    """fastscore.f1_text-compatible callable backed by one lookup column (exact / robust / blend / sub_d)."""
    ci = {c: i for i, c in enumerate(cause_ids)}
    T = tabs[column]

    def f(reason, cause):
        return float(T[reason.strip()][ci[cause]])
    return f


def image_text_entries(objs, gt_objs, tabs, cause_idx):
    """-> (tsum (n_columns, K), tcnt (K,)) for one image: matched anomaly GT (same class, IoU>=0.5, greedy 1-1)."""
    K = len(cause_idx)
    names = list(tabs)
    tsum = np.zeros((len(names), K))
    tcnt = np.zeros(K)
    if not any(o.get("label") in fastscore.ANOMALY for o in gt_objs):
        return tsum, tcnt
    for gi, pi, _ in fastscore.match_anomalies(objs, gt_objs):
        c = cause_idx[gt_objs[gi]["cause"]]
        tcnt[c] += 1
        r = objs[pi].get("reason")
        if isinstance(r, str) and r.strip():
            r = r.strip()
            for v, name in enumerate(names):
                val = float(tabs[name][r][c])
                tsum[v, c] += val if np.isfinite(val) else 0.0
    return tsum, tcnt


def gt_cause_counts(gt_objs, cause_idx) -> np.ndarray:
    n = np.zeros(len(cause_idx))
    for o in gt_objs:
        if o.get("label") in fastscore.ANOMALY:
            n[cause_idx[o["cause"]]] += 1
    return n


# ----------------------------------------------------------------------------- results / aggregation
@dataclass
class ModResult:
    mod: str
    keys: list
    stats: np.ndarray        # (n, 3, 4) per class [sum_r, n_gt, sum_s, n_pred]
    tsum: np.ndarray         # (n, n_columns, K) text sums per lookup column (tnames)
    tcnt: np.ndarray         # (n, K) matched anomaly GT per cause
    gcnt: np.ndarray         # (n, K) anomaly GT per cause
    tnames: tuple = BASE_COLS

    def rows(self, keyset=None) -> np.ndarray:
        if keyset is None:
            return np.arange(len(self.keys))
        return np.array([i for i, k in enumerate(self.keys) if k in keyset], dtype=np.int64)

    def copy(self) -> "ModResult":
        return ModResult(self.mod, list(self.keys), self.stats.copy(), self.tsum.copy(), self.tcnt.copy(),
                         self.gcnt.copy(), tuple(self.tnames))

    def text_sums(self, variant: str) -> np.ndarray:
        """(n, K) per-image matched-text score sums under a text variant (for per-image loss attribution only:
        sub = mean over the reference draws, mean3 = mean of exact/sub/robust, min3 = element-wise min of them;
        the dataset-level metric of composite variants is NOT a sum of these - use summarize())."""
        names = list(self.tnames)
        col = lambda n: self.tsum[:, names.index(n), :]  # noqa: E731
        subs = [i for i, t in enumerate(names) if t.startswith("sub_")]
        sub = self.tsum[:, subs, :].mean(axis=1) if subs else col("exact")
        if variant in BASE_COLS:
            return col(variant)
        if variant == "sub":
            return sub
        trio = np.stack([col("exact"), sub, col("robust")])
        if variant == "mean3":
            return trio.mean(axis=0)
        if variant == "min3":
            return trio.min(axis=0)
        raise ValueError(f"unknown text variant {variant!r}")


def summarize(res: dict, keyset=None, variant: str = "exact", cause_ids=None) -> dict:
    """Exact official metric from cached per-image statistics (optionally on a key subset)."""
    st, ts, tc, gc = [], [], [], []
    for r in res.values():
        idx = r.rows(keyset)
        st.append(r.stats[idx]); ts.append(r.tsum[idx]); tc.append(r.tcnt[idx]); gc.append(r.gcnt[idx])
    stats = np.concatenate(st) if st else np.zeros((0, 3, 4))
    tot = stats.sum(axis=0) if len(stats) else np.zeros((3, 4))
    per = {}
    for i, c in enumerate(CLASSES):
        sr, ng, ss, npd = tot[i]
        R = sr / ng if ng else 0.0
        P = ss / npd if npd else 0.0
        F = 2 * R * P / (R + P) if (R + P) > 0 else 0.0
        per[c] = {"F1_c": F, "R_c": R, "P_c": P, "n_gt": int(ng), "n_pred": int(npd)}
    used = [c for c in CLASSES if per[c]["n_gt"] > 0 or per[c]["n_pred"] > 0]
    f1 = float(np.mean([per[c]["F1_c"] for c in used])) if used else 0.0

    first = res[next(iter(res))] if res else None
    K = first.tcnt.shape[1] if first is not None else 0
    tnames = list(first.tnames) if first is not None else list(BASE_COLS)
    TS = np.concatenate(ts).sum(axis=0) if ts else np.zeros((len(tnames), K))       # (n_columns, K)
    Nm = np.concatenate(tc).sum(axis=0) if tc else np.zeros(K)
    Ng = np.concatenate(gc).sum(axis=0) if gc else np.zeros(K)
    cids = cause_ids or [str(i) for i in range(K)]
    present = [k for k in range(K) if Ng[k] > 0]
    guard_ok = all(Nm[k] > 0 for k in present)

    def one(col_sums):
        """fastscore.f1_text semantics for one lookup column -> (F1_TEXT, raw, per-cause means, why)."""
        if not present:
            return 0.0, 0.0, {}, "no anomaly GT"
        if not guard_ok:
            return 0.0, 0.0, {}, "cause unmatched: " + ",".join(cids[k] for k in present if Nm[k] == 0)
        m = col_sums[present] / Nm[present]
        means = {cids[k]: float(v) for k, v in zip(present, m)}
        if (m <= 0).any():
            return 0.0, 0.0, means, "mean<=0"
        raw_ = float(len(m) / np.sum(1.0 / m))
        return min(max((raw_ - 0.30) / 0.40, 0.0), 1.0), raw_, means, None

    def truth(name):
        if name in BASE_COLS:
            return one(TS[tnames.index(name)])
        if name == "sub":
            parts = [one(TS[i]) for i, t in enumerate(tnames) if t.startswith("sub_")]
            if not parts:
                return one(TS[tnames.index("exact")])
            keys_ = parts[0][2].keys()
            return (float(np.mean([p[0] for p in parts])), float(np.mean([p[1] for p in parts])),
                    {c: float(np.mean([p[2][c] for p in parts if c in p[2]])) for c in keys_},
                    next((p[3] for p in parts if p[3]), None))
        trio = [truth(t) for t in ("exact", "sub", "robust")]
        agg = np.mean if name == "mean3" else np.min
        keys_ = trio[0][2].keys()
        return (float(agg([t[0] for t in trio])), float(agg([t[1] for t in trio])),
                {c: float(agg([t[2][c] for t in trio if c in t[2]])) for c in keys_},
                next((t[3] for t in trio if t[3]), None))

    if variant not in VARIANTS:
        raise ValueError(f"unknown text variant {variant!r}")
    text, raw, means, why = truth(variant)
    per_cause = {cids[k]: {"n_gt": int(Ng[k]), "n_matched": int(Nm[k]), "mean_s": means.get(cids[k])}
                 for k in present}
    # anomaly precision views (for the conservative / cliff-safe variants)
    anom = {}
    for lab in fastscore.ANOMALY:
        ks = [k for k in range(K) if cids[k].startswith(lab)]
        n_pred = per[lab]["n_pred"]
        n_match = float(Nm[ks].sum()) if ks else 0.0
        anom[lab] = {"P_soft": per[lab]["P_c"], "P_count": n_match / n_pred if n_pred else None,
                     "n_pred": n_pred, "n_matched_iou50": int(n_match), "n_gt": per[lab]["n_gt"]}
    rec_cause = {cids[k]: float(Nm[k] / Ng[k]) for k in present}
    return {"objective": 0.7 * f1 + 0.3 * text, "F1_TIoU": f1, "F1_TEXT": text, "raw": raw, "text_why": why,
            "per_class": per, "classes_used": used, "per_cause": per_cause, "guard_ok": bool(guard_ok),
            "anomaly": anom, "min_cause_recall": min(rec_cause.values()) if rec_cause else None,
            "cause_recall": rec_cause, "n_images": int(len(stats))}


def rare_counts(r: "ModResult", cause_ids: list, grp: dict):
    """-> ({rare cluster name: {n_gt, matched}}, hotspot predictions in G05..G12) from one IR ModResult.
    Rare clusters = V2_RARE (hotspot_1 restricted to G01 = 'G01-type', hotspot_2, hotspot_3); matched = IoU>=0.5
    greedy (the F1_TEXT matching); the pure-normal groups have no hotspot GT, so every prediction there is a FP."""
    ci = {c: i for i, c in enumerate(cause_ids)}
    g = np.array([grp.get(stem_of(k)) for k in r.keys], dtype=object)
    out = {}
    for cause, groups in V2_RARE:
        if cause not in ci:
            continue
        m = np.ones(len(g), dtype=bool) if groups is None else np.isin(g, list(groups))
        name = cause + ("@" + "+".join(groups) if groups else "")
        out[name] = {"n_gt": int(r.gcnt[m, ci[cause]].sum()) if len(g) else 0,
                     "matched": int(r.tcnt[m, ci[cause]].sum()) if len(g) else 0}
    nm = np.isin(g, list(NORMAL_GROUPS))
    fp = int(r.stats[nm, CLASSES.index("hotspot"), 3].sum()) if len(g) else 0
    return out, fp


@lru_cache(maxsize=1)
def _gt_v2_tables():
    """(gray, rt) IR GT-module feature tables of stage1b (labels joined onto the round-trip table) or None."""
    import pandas as pd
    p, prt = common.CACHE / "thermal_v2_train_gt.parquet", common.CACHE / "thermal_v2_train_gt_rt.parquet"
    if not p.exists():
        return None
    cols = ["key", "gt_idx", "mod", "label", "group", "cause", "v2_dself", "v2_zknn"]
    t = pd.read_parquet(p, columns=cols)
    t = t[t["mod"] == "IR"].drop(columns="mod").reset_index(drop=True)
    rt = None
    if prt.exists():
        rt = pd.read_parquet(prt, columns=["key", "gt_idx", "v2_dself", "v2_zknn"]).merge(
            t[["key", "gt_idx", "label", "group", "cause"]], on=["key", "gt_idx"], how="inner")
    return t, rt


def v2_gt_domain_check(setting: dict, refs: dict | None) -> dict | None:
    """Transfer check of the v2 part of a rescue rule on ALL train IR GT modules (stage1b tables): per domain the
    fraction of hotspots / rare-cluster hotspots it flags, the panels it flags (FP) and the flags in G05..G12.
      gray      = original train gray, gray ECDF reference (the OOF condition)
      rt        = simulated pseudo-colour round trip, its own (rt) ECDF reference (what test pseudo-colour IR get)
      rt_noadapt= round trip but gray reference (= transferring gray thresholds; shows why levels are per domain)
    The fused-probability floor / keep / NMS of the rule are not applied (GT modules have no candidate scores), so
    these are upper bounds of what the rule can flag."""
    tabs = _gt_v2_tables()
    if tabs is None or refs is None or not setting:
        return None
    t, rt = tabs
    out = {"setting": setting, "pseudo_ref": refs.get("pseudo_ref")}
    variants = [("gray", t, False, refs)]
    if rt is not None:
        variants += [("rt", rt, True, refs), ("rt_noadapt", rt, True, {"pseudo": refs["gray"], "gray": refs["gray"]})]
    rk = int(setting["v2_rank_max"])
    for name, tab, pseudo, rf in variants:
        ud, uz = v2_levels(tab["v2_dself"], tab["v2_zknn"], np.full(len(tab), pseudo), rf)
        r = 0.5 * (ud + uz)
        rank = tab[["key"]].assign(r=r).groupby("key")["r"].rank(ascending=False, method="min").to_numpy()
        flag = (np.isfinite(r) & (uz >= setting["v2_u_zknn_min"]) & (ud >= setting["v2_u_dself_min"])
                & ((rank <= rk) if rk > 0 else True))
        hot = (tab["label"] == "hotspot").to_numpy()
        grp_ = tab["group"].to_numpy()
        d = {"n_hotspot": int(hot.sum()), "tpr_hotspot": float(flag[hot].mean()) if hot.any() else None,
             "n_panel": int((~hot).sum()), "fp_panel": int((flag & ~hot).sum()),
             "fpr_panel": float(flag[~hot].mean()) if (~hot).any() else None,
             "flags_G05_G12": int((flag & np.isin(grp_, list(NORMAL_GROUPS))).sum()), "rare": {}}
        for cause, groups in V2_RARE:
            m = hot & (tab["cause"] == cause).to_numpy()
            if groups:
                m &= np.isin(grp_, list(groups))
            nm = cause + ("@" + "+".join(groups) if groups else "")
            d["rare"][nm] = {"n": int(m.sum()), "tpr": float(flag[m].mean()) if m.any() else None}
        out[name] = d
    return out


def subset_stats(res: dict, variant: str, n_sub: int, frac: float, seed: int) -> dict:
    """Objective on n_sub random image subsets (Public/Private-like splits)."""
    keys = sorted({k for r in res.values() for k in r.keys})
    if not keys:
        return {"mean": None, "p10": None, "min": None, "std": None, "values": []}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_sub):
        sel = set(rng.choice(keys, size=max(1, int(round(frac * len(keys)))), replace=False).tolist())
        vals.append(summarize(res, sel, variant)["objective"])
    v = np.array(vals)
    return {"mean": float(v.mean()), "p10": float(np.percentile(v, 10)), "min": float(v.min()),
            "std": float(v.std()), "values": [round(float(x), 5) for x in v]}


def breakdown(res: dict, label_of, variant: str, cause_ids=None) -> dict:
    """{label: compact summary} for keys grouped by label_of(key)."""
    groups = {}
    for r in res.values():
        for k in r.keys:
            groups.setdefault(label_of(k), set()).add(k)
    return {g: compact(summarize(res, ks, variant, cause_ids)) for g, ks in sorted(groups.items())}


def compact(s: dict) -> dict:
    r4 = lambda x: None if x is None else round(float(x), 4)  # noqa: E731
    return {"objective": r4(s["objective"]), "F1_TIoU": r4(s["F1_TIoU"]), "F1_TEXT": r4(s["F1_TEXT"]),
            "guard_ok": s["guard_ok"], "n_images": s["n_images"], "text_why": s.get("text_why"),
            "F1_c": {c: r4(s["per_class"][c]["F1_c"]) for c in s["classes_used"]},
            "n_gt": {c: s["per_class"][c]["n_gt"] for c in CLASSES},
            "n_pred": {c: s["per_class"][c]["n_pred"] for c in CLASSES}}


# ----------------------------------------------------------------------------- workers
# Workers are started with the 'spawn' method (fork after OpenCV/BLAS thread pools were used in the parent can
# deadlock); each receives only its own shard (candidates, GT, text tables) once, at start-up.
_G: dict = {}            # per-process worker data (shard only)


def _mask_info(cache: dict, key: str):
    m = cache.get(key)
    if m is None:
        split, mod, stem = common.parse_key(key)
        m = cache[key] = D.MaskInfo(common.load_mask(split, mod, stem))
    return m


def _cands(key: str):
    c = _G["cands"].get(key)
    return c if c is not None else D.prepare_candidates(None, common.parse_key(key)[1])


def _eval_key(key, mod, params, minfo):
    objs = D.decide(_cands(key), minfo, params, mod)
    g = _G["gt"][key]
    st = fastscore.image_stats(objs, g)
    stats = np.array([st[c] for c in CLASSES], dtype=np.float64)
    tsum, tcnt = image_text_entries(objs, g, _G["tabs"], _G["cause_idx"])
    return stats, tsum, tcnt


def _handle(cmd, payload, my_keys, masks):
    if cmd == "eval":
        params, mod = payload
        return {k: _eval_key(k, mod, params, _mask_info(masks, k)) for k in my_keys[mod]}
    if cmd == "predict":
        params, mods = payload
        return {k: D.decide(_cands(k), _mask_info(masks, k), params, m, return_meta=True)
                for m in mods for k in my_keys[m]}
    if cmd == "ping":
        return {}
    raise ValueError(cmd)


def _worker_loop(conn, init: dict):
    import cv2
    cv2.setNumThreads(1)
    global _G
    _G = init
    keys = init["keys"]
    my_keys = {m: [k for k in keys if common.parse_key(k)[1] == m] for m in common.MODS}
    masks = {}
    while True:
        try:
            cmd, payload = conn.recv()
        except (EOFError, KeyboardInterrupt):
            break
        if cmd == "stop":
            break
        try:
            conn.send(("ok", _handle(cmd, payload, my_keys, masks)))
        except Exception:
            conn.send(("err", traceback.format_exc()))
    conn.close()


class Evaluator:
    """Persistent sharded worker pool over a fixed key set. gt=None for test (predict only)."""

    def __init__(self, keys, cands: dict, gt: dict | None, tabs: dict | None, cause_ids: list | None,
                 workers: int, cache_entries: int = 600):
        global _G
        self.keys = sorted(keys)
        self.mod_keys = {m: [k for k in self.keys if common.parse_key(k)[1] == m] for m in common.MODS}
        self.cause_ids = cause_ids or []
        self.tnames = tuple(tabs) if tabs else BASE_COLS
        cause_idx = {c: i for i, c in enumerate(self.cause_ids)}
        gt = gt or {}
        self.gcnt = {k: gt_cause_counts(gt[k], cause_idx) for k in self.keys if k in gt}
        self.cache: OrderedDict = OrderedDict()
        self.cache_entries = int(cache_entries)
        self.n_evals = {m: 0 for m in common.MODS}
        self.n_hits = 0
        self.workers = max(1, min(int(workers), len(self.keys) or 1))
        self.procs, self.conns = [], []
        self._local_masks = {}
        if self.workers <= 1:
            _G = {"keys": self.keys, "cands": cands, "gt": gt, "tabs": tabs, "cause_idx": cause_idx}
            return
        shards = [[] for _ in range(self.workers)]
        for m in common.MODS:                        # LPT balance per modality on candidate + GT counts
            load = np.zeros(self.workers)
            wt = {k: 5 + len(cands.get(k, ())) + len(gt.get(k, ())) for k in self.mod_keys[m]}
            for k in sorted(self.mod_keys[m], key=lambda k: -wt[k]):
                w = int(np.argmin(load))
                shards[w].append(k)
                load[w] += wt[k]
        ctx = mp.get_context("spawn")
        env_threads = os.environ.get("OMP_NUM_THREADS")
        os.environ["OMP_NUM_THREADS"] = "1"          # inherited by the spawned interpreters
        try:
            for sh in shards:
                init = {"keys": sh, "cands": {k: cands[k] for k in sh if k in cands},
                        "gt": {k: gt[k] for k in sh if k in gt}, "tabs": tabs, "cause_idx": cause_idx}
                a, b = ctx.Pipe()
                p = ctx.Process(target=_worker_loop, args=(b, init), daemon=True)
                p.start()
                b.close()
                self.procs.append(p)
                self.conns.append(a)
        finally:
            if env_threads is None:
                os.environ.pop("OMP_NUM_THREADS", None)
            else:
                os.environ["OMP_NUM_THREADS"] = env_threads
        self._broadcast("ping", None)

    # -- plumbing
    def _broadcast(self, cmd, payload) -> dict:
        if self.workers <= 1:
            my = {m: list(self.mod_keys[m]) for m in common.MODS}
            return _handle(cmd, payload, my, self._local_masks)
        for c in self.conns:
            c.send((cmd, payload))
        out, errs = {}, []
        for c, p in zip(self.conns, self.procs):
            while not c.poll(5.0):                   # never hang on a dead worker
                if not p.is_alive():
                    self.close()
                    raise RuntimeError(f"stage5 worker {p.pid} died (exit code {p.exitcode})")
            status, res = c.recv()
            if status == "err":
                errs.append(res)
            else:
                out.update(res)
        if errs:
            raise RuntimeError("stage5 worker failed:\n" + errs[0])
        return out

    def close(self):
        for c in self.conns:
            try:
                c.send(("stop", None))
                c.close()
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
        self.procs, self.conns = [], []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    # -- API
    def eval_mod(self, params: dict, mod: str) -> ModResult:
        sig = mod + "|" + D.params_signature(params, mod)
        if sig in self.cache:
            self.cache.move_to_end(sig)
            self.n_hits += 1
            return self.cache[sig]
        out = self._broadcast("eval", (params, mod))
        ks = self.mod_keys[mod]
        K = len(self.cause_ids)
        r = ModResult(mod, ks,
                      np.stack([out[k][0] for k in ks]) if ks else np.zeros((0, 3, 4)),
                      np.stack([out[k][1] for k in ks]) if ks else np.zeros((0, len(self.tnames), K)),
                      np.stack([out[k][2] for k in ks]) if ks else np.zeros((0, K)),
                      np.stack([self.gcnt[k] for k in ks]) if ks else np.zeros((0, K)), self.tnames)
        self.cache[sig] = r
        self.n_evals[mod] += 1
        while len(self.cache) > self.cache_entries:
            self.cache.popitem(last=False)
        return r

    def evaluate(self, params: dict, mods=common.MODS) -> dict:
        return {m: self.eval_mod(params, m) for m in mods if self.mod_keys[m]}

    def predict(self, params: dict, mods=common.MODS) -> dict:
        """{key: (objs, meta)} for every key of the given modalities."""
        return self._broadcast("predict", (params, [m for m in mods if self.mod_keys[m]]))


# ----------------------------------------------------------------------------- learned scorers
def fit_lr_models(df, mod: str, seed: int = 2026):
    """Logistic 'learned' score models on OOF candidates of one modality (stage5_decide.LR_FEATS).
    module: candidate is a true module (gt_iou >= 0.5, any class); anom / anom_det: true anomaly module
    (with / without the Stage-3 p_anom feature). Features = stage5_decide.LR_FEATS[name] + the LR_EXTRA Stage-2
    consensus columns present in the table. Coefficients are returned in raw feature units.
    models['by_fold'][str(f)] = the same models fitted WITHOUT fold f's images: decide() scores an OOF image of fold
    f with them (cross-fitted, so the search / selection / reported OOF objective never use in-sample logistic
    scores); the all-fold models are used for test.  Also reports in-sample and fold-cross-fitted ROC-AUC."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    d = df[df["mod"] == mod]
    if len(d) < 20 or not {"gt_iou", "gt_label"} <= set(d.columns):
        return None, {"skipped": "no OOF GT columns / too few candidates"}
    C = D.prepare_candidates(d, mod)
    gi = d["gt_iou"].to_numpy(dtype=np.float64, na_value=0.0)
    gl = d["gt_label"].astype(object).where(d["gt_label"].notna(), "").to_numpy()
    fo = common.fold_of()
    folds = np.array([fo.get(s, -1) for s in d["stem"]])
    ys = {"module": gi >= 0.5, "anom": (gl == common.ANOM[mod]) & (gi >= 0.5)}
    ys["anom_det"] = ys["anom"]
    models, info = {}, {}
    by_fold = {str(f): {} for f in sorted(set(folds.tolist())) if f >= 0}
    arch = {"p_anom_convnext", "p_anom_swin"} <= set(d.columns) and d["p_anom_convnext"].notna().any() \
        and d["p_anom_swin"].notna().any()
    for name, base in D.LR_FEATS.items():
        if arch and "p_anom_f" in base:                  # the two classifiers as separate fusion inputs
            i = base.index("p_anom_f")
            base = tuple(base[:i]) + ("p_cnx_f", "p_swin_f") + tuple(base[i + 1:])
        feats = tuple(base) + tuple(x for x in D.LR_EXTRA.get(name, ()) if x in d.columns and d[x].notna().any())
        y = ys[name].astype(int)
        if y.sum() < 5 or (1 - y).sum() < 5:
            info[name] = {"skipped": f"positives={int(y.sum())}"}
            continue
        X = D.lr_features(C, feats)

        def fit(Xa, ya):
            sc = StandardScaler().fit(Xa)
            lr = LogisticRegression(C=1.0, max_iter=3000, random_state=seed).fit(sc.transform(Xa), ya)
            return sc, lr
        sc, lr = fit(X, y)
        coef = lr.coef_[0] / sc.scale_
        b = float(lr.intercept_[0] - np.sum(lr.coef_[0] * sc.mean_ / sc.scale_))
        models[name] = {"feats": list(feats), "coef": [float(c) for c in coef], "intercept": b}
        p_in = lr.predict_proba(sc.transform(X))[:, 1]
        p_cf = np.full(len(y), np.nan)
        for f in sorted(set(folds)):
            tr, te = folds != f, folds == f
            if y[tr].sum() >= 3 and (1 - y[tr]).sum() >= 3 and te.any():
                s2, l2 = fit(X[tr], y[tr])
                p_cf[te] = l2.predict_proba(s2.transform(X[te]))[:, 1]
                if str(f) in by_fold:
                    cf = l2.coef_[0] / s2.scale_
                    by_fold[str(f)][name] = {
                        "feats": list(feats), "coef": [float(c) for c in cf],
                        "intercept": float(l2.intercept_[0] - np.sum(l2.coef_[0] * s2.mean_ / s2.scale_))}
        ok = np.isfinite(p_cf)
        info[name] = {"n": int(len(y)), "pos": int(y.sum()), "auc_in_sample": float(roc_auc_score(y, p_in)),
                      "auc_cross_fit": (float(roc_auc_score(y[ok], p_cf[ok]))
                                        if ok.sum() > 10 and 0 < y[ok].sum() < ok.sum() else None),
                      "coef": dict(zip(feats, [round(float(c), 4) for c in coef])), "intercept": round(b, 4)}
    if not {"module", "anom"} <= set(models):
        return None, info
    # a fold whose cross-fitted module / anom model could not be fitted (too few positives elsewhere) has no entry
    # -> its images fall back to the all-fold model (reported)
    models["by_fold"] = {f: m for f, m in by_fold.items() if {"module", "anom"} <= set(m)}
    info["cross_fitted_folds"] = sorted(models["by_fold"])
    info["folds_without_cross_fit"] = sorted(set(by_fold) - set(models["by_fold"]))
    return models, info


# ----------------------------------------------------------------------------- misc helpers
def json_hash(obj) -> str:
    import hashlib
    import json
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def stem_of(key: str) -> str:
    return common.parse_key(key)[2]


def write_json_atomic(path, obj):
    """common.write_json via tmp file + rename (an interrupted run never leaves a truncated state file)."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    common.write_json(tmp, obj)
    os.replace(tmp, path)
