# -*- coding: utf-8 -*-
"""Stage 3a v3 (contract: SCHEMAS_V2.md section 7.2, WP-E): rectified IR module crops of both views + thermal_v3
tabular features. CPU only, resumable.

    python src/s3v2_crops.py [--steps gt,oof,test,v3] [--folds 0,..] [--workers N] [--force]

Steps (a set is rebuilt when its meta is missing, its signature changed - other stems, other candidates file,
other pseudo-labels, other config - or with --force):
  gt    sets `gt` (every train IR GT object, orig view) and `gtagc` (the same objects cut from the AGC copy)
  oof   sets `oof` (OOF IR candidates of the orig view) and `oofagc` (OOF IR candidates of the agc view), with
        targets from our own IoU matching against the GT (1: IoU >= cand_pos_iou with a hotspot GT, -1: ambiguous,
        0: normal / background) and the orig -> agc twin of every candidate (twin_row; root cause B of v1: the
        candidate rows had no domain-shifted counterpart)
  test  set `test` (test IR candidates); target -2 unless the module is pseudo-labelled (V.PL_DIR): pos -> 1,
        hardneg -> 0
  v3    {set}_IR.v3.parquet for every finished set: thermal_v3 features on the view's gray, module set = the
        v1 rule V(row) (stage3.v2set): base set B = de-duplicated candidates of the same (key, view); a row that is
        a member of B -> 'base'; else the row's quad replaces its max-IoU member ('replace', IoU > replace_iou) or
        is added ('add'); a train image without candidates uses its GT quads ('gt_fallback'). Levels from
        thermal_v3.ecdf_levels(domain, split). n_modules = GT objects of the image (train) / |B| (test).

Pixels: V.load_ir(view_kind("detrend3", view)) in stored channel order (s3v2_common.CH); geometry S = 256,
pad = 16 (v1 rectify_padded), so training can re-rectify a jittered quad from the padded crop.
The --folds option only matters in SMOKE (crops for the stems of those smoke folds).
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
import stage3_v2 as SV2  # v1: base_set, resolve_base, cand_arrays
import thermal_v3 as T3

C = V.C

CAND_KEEP = ["f_vote", "f_vote_fold", "f_fold_frac", "f_max_anom", "f_max_panel", "f_anom_seg", "f_anom_obb",
             "f_anom_obbg", "mask_frac"]
ROW_COLS = ["row", "key", "split", "mod", "stem", "view", "domain", "source", "cand_id", "gt_idx", "label", "target",
            "cause", "group", "fold", "segment", "poly", "best_iou", "match_gt_idx", "anom_iou", "pl_kind", "pl_fold",
            "pl_image", "twin_row"]
PL_KINDS = ("pos", "hardneg", "panel", "amb")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ============================================================================ GT helpers
def gt_causes(labels: list, reasons: list) -> list:
    """Cause cluster of every hotspot GT sentence by BANK LOOKUP only (rule R10: never the live BERTScore path)."""
    from stage5_decide import cluster_of_sentence
    memo, out = {}, []
    for lb, rs in zip(labels, reasons):
        if lb != SC.ANOM:
            out.append(None)
            continue
        if rs not in memo:
            memo[rs] = cluster_of_sentence(rs, lb, allow_live=False)
        out.append(memo[rs])
    return out


def _gt_objects(stem: str) -> list:
    return C.load_gt("IR")[C.key_of("train", "IR", stem)]


def match_gt(cand_quads: list, gt_quads: list, gt_labels: list, gt_causes_: list) -> list:
    """For every candidate quad: (best_iou, best_gt_idx, best_label, anom_iou, anom_cause) against the GT quads."""
    from shapely import STRtree
    G = [C.to_shapely(q) for q in gt_quads]
    tree = STRtree(G) if G else None
    out = []
    for q in cand_quads:
        pg = C.to_shapely(q)
        best, bi, an, ac = 0.0, -1, 0.0, None
        if tree is not None and not pg.is_empty:
            for j in tree.query(pg, predicate="intersects"):
                j = int(j)
                v = SC._iou(pg, G[j])
                if v > best:
                    best, bi = v, j
                if gt_labels[j] == SC.ANOM and v > an:
                    an, ac = v, gt_causes_[j]
        out.append((best, bi, gt_labels[bi] if bi >= 0 else None, an, ac))
    return out


def cand_target(anom_iou: float, pos_iou: float, amb_iou: float) -> int:
    """1: IoU with a hotspot GT >= pos_iou; -1: in [amb_iou, pos_iou) (never trained / evaluated on); else 0."""
    return 1 if anom_iou >= pos_iou else (-1 if anom_iou >= amb_iou else 0)


# ============================================================================ row tables
def gt_frame(stems: list, view: str) -> pd.DataFrame:
    G, fo, seg = C.groups(), V.fold_of(), V.segment_of()
    rows = []
    for stem in stems:
        key = C.key_of("train", "IR", stem)
        objs = _gt_objects(stem)
        causes = gt_causes([o["label"] for o in objs], [o.get("reason") for o in objs])
        dom = V.domain_of(key, view)
        for i, (o, cz) in enumerate(zip(objs, causes)):
            is_a = o["label"] == SC.ANOM
            rows.append({"key": key, "split": "train", "mod": "IR", "stem": stem, "view": view, "domain": dom,
                         "source": "gt", "cand_id": -1, "gt_idx": i, "label": o["label"], "target": int(is_a),
                         "cause": cz if is_a else None, "group": G[stem], "fold": int(fo[stem]),
                         "segment": seg[stem], "poly": C.poly_to_json(C.quad_from_points(o["points"])),
                         "best_iou": 1.0, "match_gt_idx": i, "anom_iou": 1.0 if is_a else 0.0})
    df = pd.DataFrame(rows, columns=[c for c in ROW_COLS if c not in ("row", "pl_kind", "pl_fold", "pl_image",
                                                                       "twin_row")])
    df["pl_kind"] = pd.Series([None] * len(df), dtype=object)
    df["pl_fold"] = np.int64(-1)
    df["pl_image"] = False
    return df


def load_candidates(set_name: str, stems: list) -> pd.DataFrame:
    """IR candidates of the set's split and view, restricted to `stems`, sorted by (key, cand_id)."""
    path = SC.cands_path(set_name)
    df = V.load_df(path)
    miss = [c for c in ("key", "mod", "stem", "view", "cand_id", "poly", "f_vote", "mask_frac") if c not in df.columns]
    if miss:
        raise KeyError(f"{path} lacks columns {miss} (SCHEMAS_V2.md section 6.3 candidates schema)")
    df = df[(df["mod"] == "IR") & (df["view"] == SC.SET_VIEW[set_name]) & df["stem"].isin(set(stems))]
    df = df.sort_values(["key", "cand_id"]).reset_index(drop=True)
    if df.duplicated(["key", "cand_id"]).any():
        raise ValueError(f"{path}: duplicate (key, view, cand_id) among the IR {SC.SET_VIEW[set_name]} candidates")
    return df


def cand_frame(set_name: str, stems: list) -> pd.DataFrame:
    split, view = SC.SET_SPLIT[set_name], SC.SET_VIEW[set_name]
    c = SC.s3()
    cd = load_candidates(set_name, stems)
    keep = [k for k in CAND_KEEP if k in cd.columns]
    df = cd[["key", "stem", "cand_id"] + keep].copy()
    df["cand_id"] = df["cand_id"].astype(np.int64)
    df["poly"] = [C.poly_to_json(C.order_quad(C.poly_from_json(p))) for p in cd["poly"]]
    df["split"], df["mod"], df["view"], df["source"], df["gt_idx"] = split, "IR", view, "cand", np.int64(-1)
    df["domain"] = [V.domain_of(k, view) for k in df["key"]]
    df["pl_kind"] = pd.Series([None] * len(df), dtype=object)
    df["pl_fold"] = np.int64(-1)
    df["pl_image"] = False
    if split == "test":
        df["group"], df["fold"], df["segment"] = "", np.int64(-1), ""
        df["label"] = pd.Series([None] * len(df), dtype=object)
        df["cause"] = pd.Series([None] * len(df), dtype=object)
        df["target"], df["best_iou"], df["match_gt_idx"], df["anom_iou"] = np.int64(-2), np.nan, np.int64(-1), np.nan
        return attach_pseudo(df)
    G, fo, seg = C.groups(), V.fold_of(), V.segment_of()
    df["group"] = [G[s] for s in df["stem"]]
    df["fold"] = np.array([int(fo[s]) for s in df["stem"]], np.int64)
    df["segment"] = [seg[s] for s in df["stem"]]
    if "fold" in cd.columns and len(cd):
        bad = int((cd["fold"].to_numpy(np.int64) != df["fold"].to_numpy(np.int64)).sum())
        if bad:
            raise RuntimeError(f"{SC.cands_path(set_name)}: {bad} IR OOF candidates whose `fold` is not the strict "
                               f"fold of their stem (rule R8) - the candidates were not built on the strict folds")
    pos_iou, amb_iou = float(c["cand_pos_iou"]), float(c["cand_amb_iou"])
    res = {k: [] for k in ("best_iou", "match_gt_idx", "anom_iou", "cause", "target", "label")}
    for key, sub in df.groupby("key", sort=False):
        objs = _gt_objects(C.parse_key(key)[2])
        labels = [o["label"] for o in objs]
        causes = gt_causes(labels, [o.get("reason") for o in objs])
        mt = match_gt([C.poly_from_json(p) for p in sub["poly"]], [C.quad_from_points(o["points"]) for o in objs],
                      labels, causes)
        for b, bi, bl, an, ac in mt:
            t = cand_target(an, pos_iou, amb_iou)
            res["best_iou"].append(b)
            res["match_gt_idx"].append(bi if b >= 0.1 else -1)
            res["anom_iou"].append(an)
            res["cause"].append(ac if t == 1 else None)
            res["target"].append(t)
            res["label"].append(SC.ANOM if t == 1 else ("solar_panel" if (b >= 0.5 and bl == "solar_panel")
                                                         else "none"))
    for k, v in res.items():                 # groupby(sort=False) on a key-sorted frame keeps the row order
        df[k] = pd.Series(v, index=df.index, dtype=object if k in ("cause", "label") else None)
    df["target"] = df["target"].astype(np.int64)
    df["match_gt_idx"] = df["match_gt_idx"].astype(np.int64)
    return df


def pl_paths() -> dict:
    return {"rows": V.PL_DIR / "pseudo_labels_ir.parquet", "images": V.PL_DIR / "images.parquet"}


def attach_pseudo(df: pd.DataFrame, pl: pd.DataFrame | None = None, images: pd.DataFrame | None = None,
                  cfg: dict | None = None) -> pd.DataFrame:
    """Pseudo-label columns of the test rows (section 7.2): every candidate takes the pl_kind of the pseudo-label
    module of the same key it overlaps most, if that IoU >= pl.match_iou; pos -> target 1 (pl.use_pos), hardneg ->
    target 0 (pl.use_hardneg), everything else stays -2. pl_fold = V.pl_fold(stem) for every test row. pl_image =
    the image is pseudo-labelled (used_det for the detectors, or it carries a pos / hardneg module): its rows are
    scored by the held-out fold model only (section 7.4)."""
    c = (cfg or SC.s3())["pl"]
    if pl is None:
        pl = V.load_df(pl_paths()["rows"])
        images = V.load_df(pl_paths()["images"])
    miss = [k for k in ("key", "stem", "poly", "pl_kind") if k not in pl.columns]
    if miss:
        raise KeyError(f"pseudo_labels_ir.parquet lacks columns {miss} (SCHEMAS_V2.md section 6.4)")
    bad = sorted(set(pl["pl_kind"].dropna().unique()) - set(PL_KINDS))
    if bad:
        raise ValueError(f"pseudo_labels_ir.parquet: unknown pl_kind values {bad} (expected {PL_KINDS})")
    df = df.copy()
    df["pl_fold"] = np.array([V.pl_fold(s) for s in df["stem"]], np.int64)
    img = set(pl.loc[pl["pl_kind"].isin(["pos", "hardneg"]), "stem"])
    if images is not None and len(images) and "used_det" in images.columns:
        img |= set(images.loc[images["used_det"].astype(bool), "stem"])
    df["pl_image"] = df["stem"].isin(img).to_numpy()
    kinds = np.array([None] * len(df), dtype=object)
    tgt = df["target"].to_numpy(np.int64).copy()
    thr = float(c["match_iou"])
    by_key = {k: g for k, g in pl.groupby("key", sort=False)}
    loc = {lab: i for i, lab in enumerate(df.index)}
    for key, sub in df.groupby("key", sort=False):
        g = by_key.get(key)
        if g is None:
            continue
        idx, iou = SC.best_iou_match([C.poly_from_json(p) for p in sub["poly"]],
                                     [C.poly_from_json(p) for p in g["poly"]])
        gk = g["pl_kind"].to_numpy()
        for lab, j, v in zip(sub.index, idx, iou):
            if j < 0 or v < thr or gk[j] is None or (isinstance(gk[j], float) and np.isnan(gk[j])):
                continue
            i = loc[lab]
            kinds[i] = str(gk[j])
            if gk[j] == "pos" and bool(c.get("use_pos", True)):
                tgt[i] = 1
            elif gk[j] == "hardneg" and bool(c.get("use_hardneg", True)):
                tgt[i] = 0
    df["pl_kind"] = pd.Series(kinds, index=df.index, dtype=object)
    df["target"] = tgt
    df.loc[df["target"] == 1, "label"] = SC.ANOM
    df.loc[df["target"] == 0, "label"] = "solar_panel"
    return df


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Canonical row order of a crop set + the `row` column (position in the .npy memmap)."""
    df = df.sort_values(["key", "source", "gt_idx", "cand_id"]).reset_index(drop=True)
    df["row"] = np.arange(len(df), dtype=np.int64)
    df["twin_row"] = np.int64(-1)
    return df


# ============================================================================ crop worker
def _crop_job(job: dict):
    """Rectify all quads of one image into the shared memmap; returns their module stats."""
    Sz, pad = job["S"], job["pad"]
    img = V.load_ir(V.view_kind("detrend3", job["view"]), job["split"], job["stem"])
    mm = np.load(job["npy"], mmap_mode="r+")
    out = []
    try:
        for row, q in zip(job["rows"], job["quads"]):
            pc = SC.rectify_padded(img, np.asarray(q, np.float64), Sz, pad)
            mm[row] = pc
            out.append(SC.module_stats_v3(SC.core_of(pc, Sz, pad)))
        mm.flush()
    finally:
        del mm
    return job["rows"], out


def build_set(name: str, df: pd.DataFrame, workers: int, sig: dict) -> pd.DataFrame:
    """Write {name}_IR.npy / .parquet / .json for the prepared rows of df (one crop per row)."""
    paths = SC.crop_paths(name)
    Sz, pad, Pz = SC.crop_geom()
    N = len(df)
    SC.CROPS.mkdir(parents=True, exist_ok=True)
    for k in ("meta", "v3meta"):               # the set is being rebuilt: its done flags go first
        if paths[k].exists():
            paths[k].unlink()
    tmp = V.guard_write(paths["npy"].with_name(paths["npy"].stem + ".tmp.npy"))
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(max(N, 1), Pz, Pz, 3))
    del mm
    jobs = []
    for stem, sub in df.groupby("stem", sort=True):
        jobs.append({"split": SC.SET_SPLIT[name], "view": SC.SET_VIEW[name], "stem": stem, "S": Sz, "pad": pad,
                     "npy": str(tmp), "rows": sub["row"].tolist(),
                     "quads": [C.poly_from_json(p).tolist() for p in sub["poly"]]})
    jobs.sort(key=lambda j: -len(j["rows"]))
    stats = [None] * N
    t0 = time.time()
    with V.timed(f"stage3v2/crops/{name}_IR ({N} crops, {len(jobs)} images)"):
        if jobs:
            with V.pool(min(workers, len(jobs))) as pool:
                for k, (rows, sts) in enumerate(pool.imap_unordered(_crop_job, jobs, chunksize=1)):
                    for r, st in zip(rows, sts):
                        stats[r] = st
                    if (k + 1) % 200 == 0:
                        log(f"   {name}_IR: {k + 1}/{len(jobs)} images  {time.time() - t0:.0f}s")
    if any(s is None for s in stats):
        raise RuntimeError(f"{name}_IR: {sum(s is None for s in stats)} rows without a crop")
    st = pd.DataFrame(stats, columns=SC.STAT_KEYS_V3).add_prefix("st_").astype(np.float32)
    df = pd.concat([df.reset_index(drop=True), st], axis=1)
    df = SC.add_ctx_columns_v3(df, ("key",))
    os.replace(tmp, paths["npy"])
    V.save_df(df, paths["index"])
    V.write_json(paths["meta"], {"set": name, "n": N, "S": Sz, "pad": pad, "P": Pz, "n_images": len(jobs),
                                 "n_pos": int((df["target"] == 1).sum()), "n_amb": int((df["target"] == -1).sum()),
                                 "n_twin": int((df["twin_row"] >= 0).sum()),
                                 "pl_kind": {str(k): int(v) for k, v in df["pl_kind"].value_counts().items()},
                                 "sec": round(time.time() - t0, 1), "smoke": V.SMOKE, "time": SC.now(),
                                 "view": SC.SET_VIEW[name], "ctx_cols": SC.CTX_COLS_V3, "channels": SC.CH,
                                 "signature": SC.norm_sig(sig)})
    log(f"[{name}_IR] {N} crops ({int((df['target'] == 1).sum())} anomalies, {int((df['twin_row'] >= 0).sum())} "
        f"with a twin) {Pz}x{Pz} -> {paths['npy']} ({paths['npy'].stat().st_size / 2**30:.2f} GB)")
    return df


# ============================================================================ signatures
def set_signature(name: str, stems: list) -> dict:
    c = SC.s3()
    sig = {"geom": list(SC.crop_geom()), "n_stems": len(stems), "stems_crc": SC.stable_hash(*sorted(stems)),
           "detrend_info": SC.file_sig(V.V2_CACHE / "ir_detrend_info.parquet"), "view": SC.SET_VIEW[name]}
    if SC.SET_SPLIT[name] == "train":
        sig["folds"] = SC.file_sig(V.folds_path())        # the rows store `fold` / `segment` of the strict folds
    if SC.SET_VIEW[name] == "agc":
        sig["agc_info"] = SC.file_sig(V.V2_CACHE / "ir_agc" / "agc_info.parquet")
    if SC.SET_SOURCE[name] == "cand":
        sig["cands"] = SC.file_sig(SC.cands_path(name))
        sig["match"] = [float(c["cand_pos_iou"]), float(c["cand_amb_iou"])]
    if name == "oof":
        sig["twin_iou"] = float(c["twin_iou"])
        sig["cands_agc_view"] = True
    if name == "test":
        sig["pl"] = [SC.file_sig(pl_paths()["rows"]), SC.file_sig(pl_paths()["images"]), dict(c["pl"])]
    return sig


def set_fresh(name: str, stems: list) -> bool:
    if not SC.set_done(name):
        return False
    meta = SC.read_meta(SC.crop_paths(name)["meta"])
    return meta.get("signature") == SC.norm_sig(set_signature(name, stems))


def v3_signature(name: str) -> dict:
    meta = SC.read_meta(SC.crop_paths(name)["meta"])
    return {"crop_time": meta.get("time"), "crop_n": meta.get("n"), "crop_sig": meta.get("signature"),
            "cands": SC.file_sig(SC.cands_path(name)), "v2set": dict(SC.s3()["v2set"]),
            "t3_params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in T3.PARAMS.items()},
            "ecdf": SC.file_sig(T3.ecdf_path()), "feat_cols": SC.V3_TABLE_COLS}


def v3_fresh(name: str) -> bool:
    if not SC.v3_done(name):
        return False
    meta = SC.read_meta(SC.crop_paths(name)["v3meta"])
    return meta.get("signature") == SC.norm_sig(v3_signature(name))


# ============================================================================ thermal_v3 tables
_FEAT_OUT = list(T3.FEATURE_COLS_V3) + list(T3.AUX_COLS_V3) + list(T3.LEGACY_COLS)


def v3_image_rows(gray: np.ndarray, mask: np.ndarray, rgb, base_quads: list, base_kind: str, targets: list,
                  cfg: dict, params: dict | None = None) -> pd.DataFrame:
    """thermal_v3 (+ legacy) features of every target of one image under the v1 module-set rule V(row).

    base_quads: the base set B (stage3_v2.resolve_base); targets: dicts {'quad', 'self_pos'} where self_pos is the
    index of the target inside B or -1. A member of B is evaluated in the single call on B ('base', or
    'gt_fallback' when B is the image's GT quads); any other target is evaluated in its own call on
    V = [t] + B - {b*} ('replace', b* = the member with the highest IoU > replace_iou) or V = [t] + B ('add').
    -> one row per target, in order: FEATURE_COLS_V3 + AUX_COLS_V3 + LEGACY_COLS + tv_mode, tv_n_set, tv_rep_iou."""
    nB = len(base_quads)
    base = T3.ir_module_features_v3(gray, base_quads, mask, rgb, params) if nB else None
    rep_thr = float(cfg["replace_iou"])
    need = [np.asarray(t["quad"], np.float64) for t in targets if int(t.get("self_pos", -1)) < 0]
    bidx, biou = SC.best_iou_match(need, base_quads)
    rows, k = [], 0
    for t in targets:
        sp = int(t.get("self_pos", -1))
        if sp >= 0:
            if sp >= nB:
                raise IndexError(f"v3_image_rows: self_pos {sp} outside the base set of {nB} modules")
            vals = base.iloc[sp]
            mode, n_set, iou = ("gt_fallback" if base_kind == "gt_fallback" else "base"), nB, 1.0
        else:
            j, iou = int(bidx[k]), float(biou[k])
            k += 1
            rep = j >= 0 and iou > rep_thr
            quads = [np.asarray(t["quad"], np.float64)] + [q for i, q in enumerate(base_quads) if not (rep and i == j)]
            vals = T3.ir_module_features_v3(gray, quads, mask, rgb, params).iloc[0]
            mode, n_set = ("replace" if rep else "add"), len(quads)
        row = {c: float(vals[c]) for c in _FEAT_OUT}
        row.update(tv_mode=mode, tv_n_set=int(n_set), tv_rep_iou=float(iou))
        rows.append(row)
    return pd.DataFrame(rows, columns=_FEAT_OUT + ["tv_mode", "tv_n_set", "tv_rep_iou"])


def _v3_job(job: dict):
    t0 = time.perf_counter()
    split, stem, view = job["split"], job["stem"], job["view"]
    gray = V.load_ir(V.view_kind("gray", view), split, stem)
    mask = V.load_mask(split, "IR", stem)
    rgb = V.load_ir_rgb(split, stem, view)
    base_q, base_ids, kind, how = SV2.resolve_base(job["cands"], job["gt_quads"], job["cfg"])
    pos = {cid: i for i, cid in enumerate(base_ids)}
    targets = []
    for t in job["targets"]:
        if kind == "cand":
            sp = pos.get(int(t["cand_id"]), -1) if int(t["cand_id"]) >= 0 else -1
        elif kind == "gt_fallback":
            sp = int(t["gt_idx"]) if int(t["gt_idx"]) >= 0 else -1
        else:
            sp = -1
        targets.append({"quad": t["quad"], "self_pos": sp})
    t1 = time.perf_counter()
    feats = v3_image_rows(gray, mask, rgb, base_q, kind, targets, job["cfg"])
    feats["n_modules"] = int(job["n_gt"]) if split == "train" else len(base_q)
    info = {"stem": stem, "n_base": len(base_q), "kind": kind, "elig": how, "n_rows": len(targets),
            "load_s": t1 - t0, "feat_s": time.perf_counter() - t1}
    return job["rows"], feats, info


def build_v3(name: str, workers: int) -> pd.DataFrame:
    """{name}_IR.v3.parquet: thermal_v3 features + levels of every row of a finished crop set (one job per image)."""
    paths = SC.crop_paths(name)
    idx = SC.load_index(name, v3=False)
    split, view = SC.SET_SPLIT[name], SC.SET_VIEW[name]
    sig = v3_signature(name)
    cfg = dict(SC.s3()["v2set"])
    if paths["v3meta"].exists():
        paths["v3meta"].unlink()
    stems = sorted(idx["stem"].unique().tolist())
    cpath = SC.cands_path(name)
    if not cpath.exists():                   # never degrade silently to GT-quad module sets for every image
        raise FileNotFoundError(f"{cpath} missing - the thermal_v3 module sets are built from the Stage-2 "
                                f"candidates (step {V.producer_of(cpath)})")
    cands = load_candidates(name, stems)
    by_stem = {st: SV2.cand_arrays(g) for st, g in cands.groupby("stem", sort=False)}
    jobs = []
    for stem, sub in idx.sort_values("row").groupby("stem", sort=True):
        gq, n_gt = None, 0
        if split == "train":
            objs = _gt_objects(stem)
            gq, n_gt = [C.quad_from_points(o["points"]).tolist() for o in objs] or None, len(objs)
        jobs.append({"split": split, "view": view, "stem": stem, "cfg": cfg, "rows": sub["row"].tolist(),
                     "targets": [{"quad": C.poly_from_json(p).tolist(), "cand_id": int(ci), "gt_idx": int(gi)}
                                 for p, ci, gi in zip(sub["poly"], sub["cand_id"], sub["gt_idx"])],
                     "cands": by_stem.get(stem), "gt_quads": gq, "n_gt": n_gt})
    # cost ~ rows x module-set size: longest first so the pool does not end on one dense array image
    jobs.sort(key=lambda j: -len(j["targets"]) * (1 + len((j["cands"] or {}).get("quads", []))))
    N = len(idx)
    parts, infos = [], []
    t0 = time.time()
    with V.timed(f"stage3v2/v3/{name}_IR ({N} rows, {len(jobs)} images)"):
        if jobs:
            with V.pool(min(workers, len(jobs))) as pool:
                for k, (rows, feats, info) in enumerate(pool.imap_unordered(_v3_job, jobs, chunksize=1)):
                    feats.insert(0, "row", np.asarray(rows, np.int64))
                    parts.append(feats)
                    infos.append(info)
                    if (k + 1) % 200 == 0:
                        log(f"   v3 {name}_IR: {k + 1}/{len(jobs)} images  {time.time() - t0:.0f}s")
    sec = time.time() - t0
    cols = ["row"] + _FEAT_OUT + ["tv_mode", "tv_n_set", "tv_rep_iou", "n_modules"]
    out = (pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols))[cols]
    out = out.sort_values("row").reset_index(drop=True)
    if len(out) != N or (N and not np.array_equal(out["row"].to_numpy(np.int64), np.arange(N))):
        raise RuntimeError(f"v3 {name}_IR: feature rows do not cover the crop set ({len(out)} of {N})")
    for c in _FEAT_OUT + ["tv_rep_iou"]:
        out[c] = out[c].astype(np.float64)
    out["row"] = out["row"].astype(np.int64)
    out["tv_n_set"] = out["tv_n_set"].astype(np.int64)
    out["n_modules"] = out["n_modules"].astype(np.int64)
    out["tv_mode"] = out["tv_mode"].astype(object)
    lev = pd.DataFrame(np.zeros((N, len(T3.LEVEL_COLS))), columns=list(T3.LEVEL_COLS))
    dom = idx.sort_values("row")["domain"].to_numpy()
    for d in sorted(set(dom.tolist())):
        m = dom == d
        lv = T3.ecdf_levels(out.loc[m], d, split)
        lev.loc[m, list(T3.LEVEL_COLS)] = lv[list(T3.LEVEL_COLS)].to_numpy(np.float64)
    out = pd.concat([out, lev], axis=1)
    num = _FEAT_OUT + list(T3.LEVEL_COLS)
    if N and not np.isfinite(out[num].to_numpy(np.float64)).all():
        raise FloatingPointError(f"v3 {name}_IR: non-finite thermal_v3 features / levels")
    V.save_df(out, paths["v3"])
    inf = pd.DataFrame(infos, columns=["stem", "n_base", "kind", "elig", "n_rows", "load_s", "feat_s"])
    meta = {"set": name, "n": N, "n_images": len(jobs), "sec": round(sec, 1),
            "cpu_sec": round(float(inf["load_s"].sum() + inf["feat_s"].sum()), 1), "workers": workers,
            "tv_mode": {str(k): int(v) for k, v in out["tv_mode"].value_counts().items()},
            "base_kind": {str(k): int(v) for k, v in inf["kind"].value_counts().items()},
            "base_eligibility": {str(k): int(v) for k, v in inf["elig"].value_counts().items()},
            "n_set_median": float(out["tv_n_set"].median()) if N else None,
            "no_pixel_rows": int((out["v3_n_px"] == 0).sum()), "time": SC.now(), "signature": SC.norm_sig(sig)}
    V.write_json(paths["v3meta"], meta)
    log(f"[v3 {name}_IR] {N} rows / {len(jobs)} images in {sec:.1f}s (cpu {meta['cpu_sec']}s) modes "
        f"{meta['tv_mode']} base {meta['base_kind']} no-pixel rows {meta['no_pixel_rows']}")
    return out


# ============================================================================ steps
def step_gt(need: dict, args) -> None:
    stems = need["train"]
    if not args.force and set_fresh("gt", stems) and set_fresh("gtagc", stems):
        log("[gt_IR, gtagc_IR] up to date -> skip")
        return
    orig, agc = prepare(gt_frame(stems, "orig")), prepare(gt_frame(stems, "agc"))
    if not len(orig):
        raise RuntimeError("no train IR GT objects for the requested stems")
    orig["twin_row"] = SC.twin_rows(orig, agc, float(SC.s3()["twin_iou"]))
    if int((orig["twin_row"] < 0).sum()):
        raise RuntimeError("gt/gtagc: some GT objects have no AGC twin (the two frames must hold the same objects)")
    build_set("gtagc", agc, args.workers, set_signature("gtagc", stems))
    build_set("gt", orig, args.workers, set_signature("gt", stems))


def step_oof(need: dict, args) -> None:
    stems = need["train"]
    if not args.force and set_fresh("oof", stems) and set_fresh("oofagc", stems):
        log("[oof_IR, oofagc_IR] up to date -> skip")
        return
    orig, agc = prepare(cand_frame("oof", stems)), prepare(cand_frame("oofagc", stems))
    for name, df in (("oof", orig), ("oofagc", agc)):
        if not len(df):
            msg = (f"{SC.cands_path(name)} has no IR candidate of view '{SC.SET_VIEW[name]}' for the requested "
                   f"{len(stems)} train stems (step S2_cands: s2v2_candidates.py --views orig,agc)")
            if not V.SMOKE:
                raise RuntimeError(msg)
            log(f"[{name}_IR] WARN {msg}")
    orig["twin_row"] = SC.twin_rows(orig, agc, float(SC.s3()["twin_iou"]))
    n_pos = int((orig["target"] == 1).sum())
    log(f"[oof_IR] {len(orig)} orig candidates ({n_pos} anomalies), {len(agc)} agc candidates; twin found for "
        f"{int((orig['twin_row'] >= 0).sum())} ({int(((orig['twin_row'] >= 0) & (orig['target'] == 1)).sum())} of "
        f"the anomalies)")
    build_set("oofagc", agc, args.workers, set_signature("oofagc", stems))
    build_set("oof", orig, args.workers, set_signature("oof", stems))


def step_test(need: dict, args) -> None:
    stems = need["test"]
    if not args.force and set_fresh("test", stems):
        log("[test_IR] up to date -> skip")
        return
    df = prepare(cand_frame("test", stems))
    if not len(df):
        msg = f"{SC.cands_path('test')} has no IR candidate for the requested {len(stems)} test stems"
        if not V.SMOKE:
            raise RuntimeError(msg)
        log(f"[test_IR] WARN {msg}")
    log(f"[test_IR] {len(df)} candidates; pseudo-labels: {int((df['target'] == 1).sum())} pos, "
        f"{int((df['target'] == 0).sum())} hardneg rows on {int(df.loc[df['pl_image'], 'stem'].nunique())} "
        f"pseudo-labelled images")
    build_set("test", df, args.workers, set_signature("test", stems))


def step_v3(args) -> None:
    for name in SC.SETS:
        if not SC.set_done(name):
            log(f"[v3 {name}_IR] crop set missing -> skip")
        elif v3_fresh(name) and not args.force:
            log(f"[v3 {name}_IR] up to date -> skip")
        else:
            build_v3(name, args.workers)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", default="gt,oof,test,v3")
    ap.add_argument("--folds", default=None, help="SMOKE only: crops for the stems of these smoke folds")
    ap.add_argument("--workers", type=int, default=int(SC.s3()["crop_workers"]))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    bad = sorted(set(steps) - {"gt", "oof", "test", "v3"})
    if bad:
        ap.error(f"unknown steps {bad} (choose from gt, oof, test, v3)")
    folds = None if args.folds is None else [int(f) for f in args.folds.split(",") if f.strip()]
    if args.workers < 1:
        ap.error("--workers must be >= 1")
    C.seed_everything(SC.seed())
    need = SC.stems_needed(folds)
    log(f"[s3v2_crops] steps {steps} | {len(need['train'])} train / {len(need['test'])} test stems | workers "
        f"{args.workers} | {SC.env_info()}")
    if "gt" in steps:
        step_gt(need, args)
    if "oof" in steps:
        step_oof(need, args)
    if "test" in steps:
        step_test(need, args)
    if "v3" in steps:
        step_v3(args)
    summary = {}
    for name in SC.SETS:
        m = SC.read_meta(SC.crop_paths(name)["meta"]) if SC.set_done(name) else None
        summary[name] = {"n": None if m is None else m.get("n"), "v3": bool(SC.set_done(name) and v3_fresh(name))}
    print(json.dumps(summary, indent=1))
    if set(steps) == {"gt", "oof", "test", "v3"}:
        missing = [n for n, s in summary.items() if s["n"] is None or not s["v3"]]
        if missing:
            log(f"[s3v2_crops] ERROR incomplete crop sets after a full pass: {missing}")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
