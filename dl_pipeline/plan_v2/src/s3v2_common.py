# -*- coding: utf-8 -*-
"""Stage 3 (IR module classifier v3) shared helpers - contract: SCHEMAS_V2.md section 7.1 (WP-E).

torch-free: effective config, paths, crop geometry, per-module statistics of a rectified detrend3 crop, the
CTX_DEF_V3 context features, the tabular column lists, crop-set IO, the orig <-> AGC twin mapping.
Imported by s3v2_crops.py (CPU), s3v2_train.py (GPU) and s3v2_infer.py (GPU predict / CPU assemble).

Crop storage (V.SCRATCH/crops/):
  {set}_IR.npy          uint8 (N, P, P, 3) np.lib.format memmap, P = S + 2 * pad. Pixels are the view's detrend3
                        image in STORED channel order (CH: blob, rise, gray), rectified with v1 rectify_padded.
  {set}_IR.parquet      one row per crop (section 7.2 row table) + med_* (per-image medians of the st_* stats)
  {set}_IR.json         meta + signature, written last = done flag of the set
  {set}_IR.v3.parquet   thermal_v3 features + reference levels + tv_mode / tv_n_set / n_modules, keyed by `row`
  {set}_IR.v3.json      meta + signature of the v3 table
  sets: gt (train GT objects, orig), gtagc (same objects on the AGC copy), oof (OOF candidates, orig),
        oofagc (OOF candidates of the agc view), test (test candidates, orig)

Why the v1 context columns were cut down (root cause A of the v1 pseudo-colour failure): absolute levels, module
size / aspect and everything read from the global-median channel are scene shortcuts that do not transfer to the
AGC-clipped domain. What is left is relative to the image's own module set or dimensionless.
"""
from __future__ import annotations

import v2common as V  # noqa: F401  (first project import: rule R2)

import json
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

import stage3_common as S1  # v1: rectify_padded, core_of, jitter_warp, CropStore, bin_metrics, cause_metrics
import thermal_v3 as T3

C = V.C
MOD = "IR"
ANOM = "hotspot"
NORMAL_GROUPS = S1.NORMAL_GROUPS                       # G05..G12: no hotspot GT
STAGE = "STAGE_3"

rectify_padded = S1.rectify_padded
core_of = S1.core_of
jitter_warp = S1.jitter_warp
CropStore = S1.CropStore
bin_metrics = S1.bin_metrics
cause_metrics = S1.cause_metrics

# ----------------------------------------------------------------------------- config
# Keys the forked training / inference code needs that v2.yaml does not carry: taken from the v1 defaults (the v1
# "reduced" profile for val_max_normals). v2.yaml `stage3` always wins.
_V1_KEYS = ("focal_gamma", "focal_alpha", "asl", "cause_weight", "cause_beta", "warmup_frac", "min_lr_frac",
            "drop_path", "dropout", "hidden", "tab_hidden", "tab_soft_clip", "grad_clip", "workers",
            "hardneg_det_conf")
_DEFAULTS = {
    **{k: S1.S3_DEFAULTS[k] for k in _V1_KEYS},
    "jitter": {"frac": S1.S3_DEFAULTS["jitter"]["frac"], "scale": S1.S3_DEFAULTS["jitter"]["scale"]},
    "aug": {"p_flip": S1.S3_DEFAULTS["aug"]["p_flip"], "p_rot90": S1.S3_DEFAULTS["aug"]["p_rot90"]},
    "val_max_normals": 3000,
    "tab_hgb": {"threads": 8},
}
_SMOKE_DEFAULTS = {"val_max_normals": 400}


@lru_cache(maxsize=1)
def s3() -> dict:
    """Effective Stage-3 config: V.cfg()["stage3"] deep-merged over the v1 defaults of the keys v2.yaml does not
    list (losses, widths, jitter size, DataLoader workers). Treat as read-only (CLI overrides mutate a copy)."""
    out = V.deep_merge(_DEFAULTS, V.cfg()["stage3"])
    if V.SMOKE:
        out = V.deep_merge(out, {k: v for k, v in _SMOKE_DEFAULTS.items() if k not in V.cfg()["stage3"]})
    return out


def seed() -> int:
    return int(V.cfg().get("seed", 2026))


def crop_geom() -> tuple:
    """(S core size, pad, P padded size) = (256, 16, 288) with the default config."""
    c = s3()
    S = int(c["crop_size"])
    pad = int(round(S * float(c["pad_frac"])))
    return S, pad, S + 2 * pad


stable_hash = S1.stable_hash

# ----------------------------------------------------------------------------- columns
CH = {"gray": 2, "rise": 1, "blob": 0}                 # channel index inside V.load_ir("detrend3", ...) (BGR file)

STAT_KEYS_V3 = ["fg_frac", "g_mean", "g_std", "g_p95", "dr_p95", "dr_max", "blob_frac", "blob_max", "blob_elong"]
BLOB_THR = 0.25
# (ctx column, kind, stat, eps).  abs -> stat ; diff -> stat - image median ; ratio -> (stat + eps) / (median + eps)
CTX_DEF_V3 = [
    ("ctx_fg_frac", "abs", "fg_frac", 0.0),
    ("ctx_g_mean_d", "diff", "g_mean", 0.0),
    ("ctx_g_std_r", "ratio", "g_std", 1.0 / 255.0),
    ("ctx_g_p95_d", "diff", "g_p95", 0.0),
    ("ctx_dr_p95_d", "diff", "dr_p95", 0.0),
    ("ctx_dr_max_d", "diff", "dr_max", 0.0),
    ("ctx_blob_frac_d", "diff", "blob_frac", 0.0),
    ("ctx_blob_max_d", "diff", "blob_max", 0.0),
    ("ctx_blob_elong", "abs", "blob_elong", 0.0),
]
CTX_COLS_V3 = [c for c, *_ in CTX_DEF_V3]
MED_KEYS_V3 = [st for _, kind, st, _ in CTX_DEF_V3 if kind != "abs"]
FEAT_COLS_V3 = list(T3.FEATURE_COLS_V3)
TAB_COLS_V3 = CTX_COLS_V3 + FEAT_COLS_V3
_LOG_COLS = {"ctx_g_std_r", "ctx_blob_elong", "g3_axis_ratio"}
TAB_TF_V3 = [1 if c in _LOG_COLS else (2 if c in T3.SLOG_COLS_V3 else 0) for c in TAB_COLS_V3]
V3_TABLE_COLS = (list(T3.FEATURE_COLS_V3) + list(T3.AUX_COLS_V3) + list(T3.LEGACY_COLS) + list(T3.LEVEL_COLS))
V3_SET_COLS = ["tv_mode", "tv_n_set", "tv_rep_iou", "n_modules"]

if len(TAB_COLS_V3) != 25 or len(set(TAB_COLS_V3)) != 25:
    raise RuntimeError(f"TAB_COLS_V3 must have 25 distinct columns, got {len(TAB_COLS_V3)}: {TAB_COLS_V3}")

SETS = ("gt", "gtagc", "oof", "oofagc", "test")
TRAIN_SETS = ("gt", "gtagc", "oof", "oofagc")
SET_VIEW = {"gt": "orig", "gtagc": "agc", "oof": "orig", "oofagc": "agc", "test": "orig"}
SET_SPLIT = {"gt": "train", "gtagc": "train", "oof": "train", "oofagc": "train", "test": "test"}
SET_SOURCE = {"gt": "gt", "gtagc": "gt", "oof": "cand", "oofagc": "cand", "test": "cand"}
TWIN_SET = {"gt": "gtagc", "oof": "oofagc"}            # orig set -> the set its twin_row points into


# ----------------------------------------------------------------------------- module statistics / context
def module_stats_v3(core: np.ndarray) -> dict:
    """Statistics of one rectified crop core (S x S x 3 uint8, stored channel order CH) over its in-mask pixels
    (gray > BLACK_THR; an (almost) empty crop falls back to all pixels, fg_frac says so):
    fg_frac, g_mean / g_std / g_p95 (gray / 255), dr_p95 / dr_max (rise = (ch1 - 128) / 127, 3x3 median first so a
    single JPEG speckle is not the maximum), blob_frac = mean(blob > 0.25), blob_max (blob = ch2 / 255),
    blob_elong = elongation of the largest `blob > 0.25` component (1.0 when there is none)."""
    core = np.asarray(core)
    if core.ndim != 3 or core.shape[2] != 3:
        raise ValueError(f"module_stats_v3 expects an HxWx3 crop, got shape {core.shape}")
    g8 = np.ascontiguousarray(core[..., CH["gray"]])
    fg = g8 > C.BLACK_THR
    nfg = int(fg.sum())
    st = {"fg_frac": nfg / float(fg.size)}
    if nfg < 0.05 * fg.size:
        fg = np.ones_like(fg)
        nfg = int(fg.size)
    g = g8[fg].astype(np.float32) * np.float32(1.0 / 255.0)
    st.update(g_mean=float(g.mean()), g_std=float(g.std()), g_p95=float(np.percentile(g, 95)))
    r = (cv2.medianBlur(np.ascontiguousarray(core[..., CH["rise"]]), 3)[fg].astype(np.float32) - 128.0) / 127.0
    st.update(dr_p95=float(np.percentile(r, 95)), dr_max=float(r.max()))
    b8 = np.ascontiguousarray(core[..., CH["blob"]])
    hot = fg & (b8 > BLOB_THR * 255.0)
    st.update(blob_frac=float(hot[fg].mean()), blob_max=float(b8[fg].max()) / 255.0)
    elong = 1.0
    if hot.any():
        n, lab, sts, _ = cv2.connectedComponentsWithStats(hot.astype(np.uint8), connectivity=8)
        if n > 1:
            j = 1 + int(np.argmax(sts[1:, cv2.CC_STAT_AREA]))
            if int(sts[j, cv2.CC_STAT_AREA]) >= max(20, int(0.002 * nfg)):       # ignore resampling speckle
                ys, xs = np.nonzero(lab == j)
                ev = np.linalg.eigvalsh(np.cov(np.stack([xs, ys]).astype(np.float64)) + 1e-9 * np.eye(2))
                elong = float(np.sqrt(max(ev[1], 0.25) / max(ev[0], 0.25)))
    st["blob_elong"] = elong
    return st


def ctx_vector_v3(st: dict, med: dict) -> np.ndarray:
    """CTX_COLS_V3-ordered context features from module stats + the per-image medians of MED_KEYS_V3."""
    out = np.empty(len(CTX_DEF_V3), np.float32)
    for i, (_, kind, k, eps) in enumerate(CTX_DEF_V3):
        x = float(st[k])
        if kind == "abs":
            out[i] = x
        elif kind == "diff":
            out[i] = x - float(med[k])
        else:
            out[i] = (x + eps) / (float(med[k]) + eps)
    return out


def add_ctx_columns_v3(df, group_cols=("key",)):
    """Adds med_* (median of the st_* stat over the rows of the same image = the module set of the crop set) and
    the ctx_* columns to a frame that has the st_* columns. One crop set holds one view, so `key` identifies the
    image; pass ("key", "view") for mixed frames."""
    import pandas as pd
    df = df.drop(columns=[c for c in df.columns if c.startswith("med_") or c in CTX_COLS_V3])
    if len(df):
        med = df.groupby(list(group_cols), sort=False)[[f"st_{k}" for k in MED_KEYS_V3]].transform("median")
    else:
        med = df[[f"st_{k}" for k in MED_KEYS_V3]].copy()
    med.columns = [f"med_{k}" for k in MED_KEYS_V3]
    ctx = {}
    for col, kind, k, eps in CTX_DEF_V3:
        x = df[f"st_{k}"].to_numpy(np.float64)
        if kind == "abs":
            ctx[col] = x
        elif kind == "diff":
            ctx[col] = x - med[f"med_{k}"].to_numpy(np.float64)
        else:
            ctx[col] = (x + eps) / (med[f"med_{k}"].to_numpy(np.float64) + eps)
    return pd.concat([df, med.astype(np.float32), pd.DataFrame(ctx, index=df.index).astype(np.float32)], axis=1)


# ----------------------------------------------------------------------------- paths
CROPS = V.SCRATCH / "crops"
PREDS = V.SCRATCH / "stage3_preds"
CKPT_ROOT = V.CKPT / "cls_ir_v3"
OUT_OOF = V.tbl("oof", "crop_cls_probs")
OUT_TEST = V.tbl("test", "crop_cls_probs")
OUT_TEST_EMB = V.TEST / "crop_cls_emb_folds.parquet"
ABLATION = V.DIAG / "stage3_v2_ablation.json"
REPORT = V.DIAG / "stage3_v2_report.json"
PROBE = V.DIAG / "stage3_v2_probe.json"
PCA_PATH = CKPT_ROOT / "pca_IR.npz"
CALIB_PATH = CKPT_ROOT / "calib_IR.json"
STATE_PATH = PREDS / "assemble_state_IR.parquet"       # per-row scores the ablation step reads


def ckpt_dir(arch: str, fold: int) -> Path:
    return CKPT_ROOT / arch / f"fold{int(fold)}"


def model_done(arch: str, fold: int) -> bool:
    d = ckpt_dir(arch, fold)
    return (d / "best.pt").exists() and (d / "DONE.json").exists()


def pred_path(arch: str, fold: int, part: str) -> Path:
    return PREDS / f"IR_{arch}_fold{int(fold)}_{part}.npz"


def crop_paths(set_name: str) -> dict:
    if set_name not in SETS:
        raise ValueError(f"crop set must be one of {SETS}, got {set_name!r}")
    b = CROPS / f"{set_name}_IR"
    return {"npy": b.with_suffix(".npy"), "index": b.with_suffix(".parquet"), "meta": b.with_suffix(".json"),
            "v3": CROPS / f"{set_name}_IR.v3.parquet", "v3meta": CROPS / f"{set_name}_IR.v3.json"}


def cands_path(set_name: str) -> Path:
    """The final (round 2 + EO) candidates table a candidate crop set / a module set is built from."""
    return V.tbl("test" if SET_SPLIT[set_name] == "test" else "oof", "candidates")


def file_sig(path) -> list | None:
    """[size, mtime_ns] of a file (staleness key of derived tables), None if missing."""
    try:
        st = Path(path).stat()
    except FileNotFoundError:
        return None
    return [int(st.st_size), int(st.st_mtime_ns)]


def jdump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, default=C._json_default)


def norm_sig(obj):
    """JSON round trip, so a signature compares equal to the one read back from a meta file."""
    return json.loads(jdump(obj))


def read_meta(path) -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise RuntimeError(f"{p} is not valid JSON ({e}); delete it and re-run s3v2_crops.py") from None


def set_done(set_name: str) -> bool:
    p = crop_paths(set_name)
    return p["meta"].exists() and p["index"].exists() and p["npy"].exists()


def v3_done(set_name: str) -> bool:
    p = crop_paths(set_name)
    return set_done(set_name) and p["v3"].exists() and p["v3meta"].exists()


def crop_sig() -> dict:
    """{set: build time of the crop set and of its v3 table} - recorded in checkpoints / predictions so stale
    downstream products can be told apart from current ones."""
    out = {}
    for name in SETS:
        p = crop_paths(name)
        m, v = read_meta(p["meta"]) if set_done(name) else None, read_meta(p["v3meta"]) if v3_done(name) else None
        out[name] = [None if m is None else m.get("time"), None if m is None else m.get("n"),
                     None if v is None else v.get("time")]
    return out


# ----------------------------------------------------------------------------- stems
def stems_needed(folds=None) -> dict:
    """{'train': stems, 'test': stems} whose crops the run needs: everything in a full run; in SMOKE the union of
    the smoke fold lists of `folds` (default V.run_folds()) and V.test_stems()."""
    if not V.SMOKE:
        return {"train": sorted(C.stems("train")), "test": sorted(C.stems("test"))}
    tr = set()
    for f in (V.run_folds() if folds is None else folds):
        a, b = V.fold_lists(int(f))
        tr |= set(a) | set(b)
    return {"train": sorted(tr), "test": sorted(V.test_stems())}


# ----------------------------------------------------------------------------- crop-set IO
def load_index(set_name: str, v3: bool = True):
    """Row table of a finished crop set (+ its v3 table merged on `row` when v3=True). Raises FileNotFoundError
    naming the producing command when the set or its v3 table is missing."""
    import pandas as pd
    p = crop_paths(set_name)
    if not set_done(set_name):
        raise FileNotFoundError(f"crop set {p['index']} missing - produced by step S3_crops "
                                f"(python src/s3v2_crops.py)")
    df = pd.read_parquet(p["index"])
    df["set"] = set_name
    if v3:
        if not v3_done(set_name):
            raise FileNotFoundError(f"{p['v3']} missing - produced by step S3_crops "
                                    f"(python src/s3v2_crops.py --steps v3)")
        t = pd.read_parquet(p["v3"])
        if len(t) != len(df):
            raise RuntimeError(f"{p['v3']} has {len(t)} rows, the crop set {len(df)} - rerun "
                               f"`python src/s3v2_crops.py --steps v3`")
        df = df.drop(columns=[c for c in t.columns if c != "row" and c in df.columns])
        df = df.merge(t, on="row", how="left", validate="one_to_one")
        if len(df) and df[FEAT_COLS_V3].isna().any().any():
            raise RuntimeError(f"{p['v3']}: thermal_v3 features missing for some rows of {set_name}_IR")
    return df


def load_crop_table(set_name: str):
    """Contract 7.1: the row table of one crop set with its v3 features, levels, tv_* and n_modules merged."""
    return load_index(set_name, v3=True)


def load_tables(sets=SETS, v3: bool = True, missing_ok=()) -> tuple:
    """Concatenated row tables of several crop sets -> (df with 'set' and 'set_id', {set_id: npy path}).
    The table index is 0..n-1; `set_id` is the position of the set in SETS (stable across calls)."""
    import pandas as pd
    frames, paths = [], {}
    for name in sets:
        if name in missing_ok and not (v3_done(name) if v3 else set_done(name)):
            continue
        df = load_index(name, v3=v3)
        sid = SETS.index(name)
        df["set_id"] = sid
        paths[sid] = str(crop_paths(name)["npy"])
        if len(df):
            frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no crop rows in sets {list(sets)} under {CROPS} - run python src/s3v2_crops.py")
    return pd.concat(frames, ignore_index=True, sort=False), paths


# ----------------------------------------------------------------------------- twins
def _iou(a, b) -> float:
    if a.is_empty or b.is_empty:
        return 0.0
    inter = a.intersection(b).area
    u = a.area + b.area - inter
    return float(inter / u) if u > 0 else 0.0


def best_iou_match(quads: list, ref_quads: list) -> tuple:
    """For every quad the index of the max-IoU reference quad and that IoU -> (idx int64 (-1 = no overlap), iou)."""
    from shapely import STRtree
    idx = np.full(len(quads), -1, np.int64)
    iou = np.zeros(len(quads), np.float64)
    if not len(ref_quads) or not len(quads):
        return idx, iou
    R = [C.to_shapely(q) for q in ref_quads]
    tree = STRtree(R)
    for i, q in enumerate(quads):
        g = C.to_shapely(q)
        if g.is_empty:
            continue
        for j in tree.query(g, predicate="intersects"):
            v = _iou(g, R[int(j)])
            if v > iou[i]:
                iou[i], idx[i] = v, int(j)
    return idx, iou


def twin_rows(orig, agc, twin_iou: float) -> np.ndarray:
    """twin_row of every row of an orig-view frame = `row` of its twin in the agc-view frame, -1 when none.
    GT rows (source 'gt'): the agc row with the same (key, gt_idx). Candidate rows: the agc candidate of the same
    key with the highest IoU, if that IoU >= twin_iou. Both frames need key, source, gt_idx, poly, row."""
    out = np.full(len(orig), -1, np.int64)
    if not len(orig) or not len(agc):
        return out
    src_o = orig["source"].to_numpy()
    is_gt = src_o == "gt"
    if is_gt.any():
        a = agc[agc["source"] == "gt"]
        m = {(k, int(g)): int(r) for k, g, r in zip(a["key"], a["gt_idx"], a["row"])}
        if len(m) != len(a):
            raise ValueError("twin_rows: duplicate (key, gt_idx) among the agc GT rows")
        pos = np.nonzero(is_gt)[0]
        out[pos] = [m.get((k, int(g)), -1) for k, g in zip(orig["key"].to_numpy()[pos],
                                                          orig["gt_idx"].to_numpy()[pos])]
    if (~is_gt).any():
        a = agc[agc["source"] == "cand"]
        by_key = {k: g for k, g in a.groupby("key", sort=False)}
        o = orig[~is_gt]
        loc = {lab: i for i, lab in enumerate(orig.index)}
        for key, sub in o.groupby("key", sort=False):
            g = by_key.get(key)
            if g is None:
                continue
            idx, iou = best_iou_match([C.poly_from_json(p) for p in sub["poly"]],
                                      [C.poly_from_json(p) for p in g["poly"]])
            rows = g["row"].to_numpy(np.int64)
            for lab, j, v in zip(sub.index, idx, iou):
                if j >= 0 and v >= float(twin_iou):
                    out[loc[lab]] = int(rows[j])
    return out


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def env_info() -> dict:
    import os
    return {"smoke": V.SMOKE, "plan": str(V.V2), "pid": os.getpid(), "schedule": V.cfg().get("schedule")}
