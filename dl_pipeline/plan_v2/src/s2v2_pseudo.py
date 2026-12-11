# -*- coding: utf-8 -*-
"""Pseudo-labels on the TEST IR images from the round-1 candidates (SCHEMAS_V2.md section 6.4, WP-D).

    python src/s2v2_pseudo.py [--force] [--workers N]          # CPU, ~3 min

Inputs : test_preds/r1/candidates.parquet (IR, view orig), thermal_v3 features + reference levels of the module set
         of every test image, inherited/v0_official_sub.json, inherited/v1_subs/probeB.json, masks.
Outputs (all under V.PL_DIR = <run tree>/cache/pseudo_labels_ir):
         pseudo_labels_ir.parquet   one row per module of K of every READY image + every pos / hardneg module of
                                    the other images (classifier pseudo-labels are row-level)
         images.parquet             one row per test IR image (ready, used_det, counts, priority)
         summary.json               counts, thresholds, r2_skip, warnings; written LAST (completion marker)
         vis/{stem}.jpg             overlays: pos red, hardneg blue, panel green, amb grey

Per image: K = v1 `stage3_v2.base_set` of the round-1 candidates; every module of K is `pos` (three detector
branches agree + v0 cross-check where required + neighbour-relative heat), `hardneg` (pseudo-colour only: probeB
called it a hotspot, the v2 detectors are silent and no heat statistic supports it), `amb` (some detector or heat
evidence, not enough for `pos`: blacked out in the detector training image, never labelled) or `panel`.
Only test images are touched; nothing here ever enters a validation list or an OOF table (rule R8).
Pure functions (unit-tested): classify_modules, image_ready, select_used_det, r2_skip.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time

import numpy as np
import pandas as pd

import v2common as V

C = V.C

VERSION = 2
KINDS = ("panel", "pos", "hardneg", "amb")
LABEL_OF = {"pos": "hotspot", "panel": "solar_panel", "hardneg": "solar_panel", "amb": None}
DET_COLS = ["f_anom_seg", "f_anom_obb", "f_anom_obbg"]
HEAT_COLS = ["u3", "v3_score", "v3_zmax", "v3_zknn_d99", "v3_zknn_d90", "v3_d95_n", "v3_d99_n", "v3_hot_excess"]
ROW_COLS = (["key", "stem", "domain", "pl_fold", "cand_id_r1", "poly", "label", "pl_kind", "image_ready", "used_det",
             "v0_hit", "probeb_hit", "f_vote"] + DET_COLS + ["u3", "v3_score", "v3_rank", "v3_zmax", "v3_zknn_d99",
                                                             "v3_zknn_d90", "v3_d95_n", "v3_d99_n", "v3_hot_excess"])
IMG_COLS = ["key", "stem", "domain", "pl_fold", "ready", "used_det", "n_modules", "n_pos", "n_pos_v0", "n_hardneg",
            "n_amb", "cover_iou", "mean_vote", "priority", "eligible", "amb_frac", "n_cands", "n_pos_v0_required",
            "n_pos_v0_ignored"]
BASE_NMS_IOU = 0.3                                      # section 6.4 step 1
BASE_MIN_VOTE = 0.5
V0_IOU = 0.5
COLORS = {"pos": (255, 0, 0), "hardneg": (0, 0, 255), "panel": (0, 200, 0), "amb": (160, 160, 160)}   # RGB


def log(msg: str) -> None:
    print(f"[s2v2_pseudo] {msg}", flush=True)


def pcfg(cfg: dict) -> dict:
    """The `stage2.pseudo` section from either the full config or the section itself."""
    if "stage2" in cfg:
        return cfg["stage2"]["pseudo"]
    if "ready" in cfg and "pos" in cfg:
        return cfg
    raise KeyError("expected V.cfg() or its stage2.pseudo section (keys ready, pos, neg, amb)")


# ============================================================================ pure rules
def heat_rank(score) -> np.ndarray:
    """In-image rank of v3_score, 1 = hottest; ties share the best rank (competition ranking)."""
    s = np.asarray(score, dtype=np.float64)
    if not len(s):
        return np.zeros(0, np.int64)
    return (s[None, :] > s[:, None]).sum(axis=1).astype(np.int64) + 1


def _need(df: pd.DataFrame, cols, what: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"{what}: missing columns {missing}")


def classify_modules(df_K: pd.DataFrame, domain: str, cfg: dict) -> pd.Series:
    """pl_kind (panel | pos | hardneg | amb) of every module of ONE image's module set K (first match in the order
    pos, hardneg, amb, panel; section 6.4 step 3). df_K: f_anom_seg/obb/obbg, v0_hit, probeb_hit, u3, v3_score,
    v3_zmax, v3_zknn_d99, v3_zknn_d90, v3_d95_n, v3_d99_n, v3_hot_excess. domain: IR_gray | IR_pseudo."""
    p = pcfg(cfg)
    if domain not in ("IR_gray", "IR_pseudo"):
        raise ValueError(f"classify_modules: domain must be IR_gray or IR_pseudo, got {domain!r}")
    _need(df_K, DET_COLS + ["v0_hit", "probeb_hit"] + HEAT_COLS, "classify_modules")
    n = len(df_K)
    if n == 0:
        return pd.Series([], index=df_K.index, dtype=object, name="pl_kind")

    def col(c):
        return df_K[c].to_numpy(np.float64)

    seg, obb, obbg = col("f_anom_seg"), col("f_anom_obb"), col("f_anom_obbg")
    det = np.maximum.reduce([seg, obb, obbg])
    v0 = df_K["v0_hit"].to_numpy(bool)
    pb = df_K["probeb_hit"].to_numpy(bool)
    pos_c, neg_c, amb_c = p["pos"], p["neg"], p["amb"]
    rank = heat_rank(col("v3_score"))
    rank_lim = max(int(pos_c["rank_max"]), int(math.ceil(float(pos_c["rank_rel"]) * n)))
    pos = ((obb >= float(pos_c["t_obb"])) & (seg >= float(pos_c["t_seg"])) & (obbg >= float(pos_c["t_gray"]))
           & (rank <= rank_lim) & (col("v3_zmax") >= float(pos_c["z_min"]))
           & (col("v3_d95_n") >= float(pos_c["d95n_min"])))
    if bool(pos_c["require_v0"][domain]):
        pos &= v0
    d99n = col("v3_d99_n")
    hardneg = np.zeros(n, bool)
    if domain == "IR_pseudo":
        zm = float(neg_c["z_max"])
        hardneg = (pb & (det <= float(neg_c["t_det_max"])) & (col("v3_zmax") <= zm) & (col("v3_zknn_d90") <= zm)
                   & (col("v3_hot_excess") <= float(neg_c["hot_excess_max"])) & (d99n <= float(np.median(d99n)))
                   & (col("u3") < float(amb_c["u_min"])))
    amb = ((det >= float(amb_c["t_det"])) | (col("u3") >= float(amb_c["u_min"]))
           | (col("v3_zknn_d99") >= float(amb_c["z99_min"])))
    kind = np.where(pos, "pos", np.where(hardneg, "hardneg", np.where(amb, "amb", "panel")))
    return pd.Series(kind, index=df_K.index, dtype=object, name="pl_kind")


def _ids(df: pd.DataFrame) -> np.ndarray:
    c = "cand_id_r1" if "cand_id_r1" in df.columns else "cand_id"
    _need(df, [c], "image_ready")
    return df[c].to_numpy(np.int64)


def image_ready(df_K: pd.DataFrame, df_all: pd.DataFrame, cover_iou: float, cfg: dict) -> bool:
    """Section 6.4 step 2: the module set K explains the whole foreground and nothing is left undecided.
    df_K: the K rows (cand_id or cand_id_r1, f_vote, poly); df_all: every round-1 candidate of the image (cand_id,
    f_vote, mask_frac, poly); cover_iou = IoU(union(K), mask)."""
    r = pcfg(cfg)["ready"]
    if len(df_K) == 0:
        return False
    _need(df_K, ["f_vote", "poly"], "image_ready(df_K)")
    _need(df_all, ["cand_id", "f_vote", "mask_frac", "poly"], "image_ready(df_all)")
    fv = df_K["f_vote"].to_numpy(np.float64)
    if not (cover_iou >= float(r["mask_iou"]) and fv.mean() >= float(r["mean_vote"])
            and fv.min() >= float(r["min_vote"])):
        return False
    lo, hi = (float(x) for x in r["amb_vote"])
    av = df_all["f_vote"].to_numpy(np.float64)
    out = (~np.isin(df_all["cand_id"].to_numpy(np.int64), _ids(df_K)) & (av >= lo) & (av <= hi)
           & (df_all["mask_frac"].to_numpy(np.float64) >= float(r.get("amb_mask_frac", 0.5))))
    if not out.any():
        return True
    kq = [C.to_shapely(_quad(p)) for p in df_K["poly"]]
    thr = float(r.get("amb_iou", 0.3))
    for p in df_all.loc[out, "poly"]:
        g = C.to_shapely(_quad(p))
        if all(_iou(g, k) < thr for k in kq):
            return False                                    # an undecided module nobody in K accounts for
    return True


def select_used_det(images: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Adds amb_frac, eligible, priority, used_det to the per-image table (section 6.4 step 4). eligible = ready AND
    n_amb / n_modules <= amb.max_frac; priority = 0-based rank among the eligible images in the lexicographic order
    (n_pos_v0 desc, n_pos desc, n_hardneg desc, mean_vote desc, stem), -1 otherwise; used_det = the best
    max_images_domain[domain] eligible images of each domain, then the best max_images overall."""
    p = pcfg(cfg)
    _need(images, ["stem", "domain", "ready", "n_modules", "n_pos", "n_pos_v0", "n_hardneg", "n_amb", "mean_vote"],
          "select_used_det")
    im = images.copy()
    nm = im["n_modules"].to_numpy(np.float64)
    im["amb_frac"] = np.where(nm > 0, im["n_amb"].to_numpy(np.float64) / np.maximum(nm, 1.0), 1.0)
    im["eligible"] = im["ready"].to_numpy(bool) & (nm > 0) & (im["amb_frac"].to_numpy() <= float(p["amb"]["max_frac"]))
    order = im[im["eligible"]].sort_values(["n_pos_v0", "n_pos", "n_hardneg", "mean_vote", "stem"],
                                           ascending=[False, False, False, False, True], kind="stable").index
    im["priority"] = -1
    im.loc[order, "priority"] = np.arange(len(order))
    im["priority"] = im["priority"].astype("int64")
    used = pd.Series(False, index=im.index)
    per_dom = p.get("max_images_domain") or {}
    taken = {}
    for i in order:
        d = im.at[i, "domain"]
        lim = per_dom.get(d)
        if lim is not None and taken.get(d, 0) >= int(lim):
            continue
        taken[d] = taken.get(d, 0) + 1
        used[i] = True
    lim = p.get("max_images")
    if lim is not None:
        keep = im[used].sort_values("priority").index[:int(lim)]
        used[:] = False
        used[keep] = True
    im["used_det"] = used.to_numpy(bool)
    return im


def r2_skip(images: pd.DataFrame, cfg: dict) -> bool:
    """Round-2 switch (section 6.4 step 7): too few pseudo-colour images qualify as detector training data."""
    n = int((images["used_det"].to_numpy(bool) & (images["domain"] == "IR_pseudo").to_numpy()).sum())
    return n < int(pcfg(cfg)["min_images_pseudo"])


# ============================================================================ geometry helpers
def _quad(p) -> np.ndarray:
    return C.poly_from_json(p) if isinstance(p, str) else np.asarray(p, dtype=np.float64)


def _iou(a, b) -> float:
    if a.is_empty or b.is_empty:
        return 0.0
    i = a.intersection(b).area
    u = a.area + b.area - i
    return float(i / u) if u > 0 else 0.0


def hit_flags(quads: list, others: list, thr: float) -> np.ndarray:
    """For every quad: does one of `others` (point lists) overlap it with IoU >= thr?"""
    out = np.zeros(len(quads), bool)
    if not len(quads) or not others:
        return out
    og = [C.to_shapely(o) for o in others]
    for i, q in enumerate(quads):
        g = C.to_shapely(q)
        out[i] = any(_iou(g, o) >= thr for o in og)
    return out


def cover_iou(quads: list, mask: np.ndarray) -> float:
    """IoU between the union of the quads (rasterised, pixel centres) and the foreground mask."""
    import cv2
    m = np.asarray(mask).astype(bool)
    r = np.zeros(m.shape, np.uint8)
    if len(quads):
        cv2.fillPoly(r, [np.round(np.asarray(q, np.float64) * 16).astype(np.int32) for q in quads], 1,
                     lineType=cv2.LINE_8, shift=4)
    u = int(np.logical_or(r > 0, m).sum())
    return float(np.logical_and(r > 0, m).sum() / u) if u else 0.0


# ============================================================================ per image
def process_image(job: dict) -> dict:
    """-> {"image": per-image record, "rows": module rows (all of K; the caller keeps what the schema asks)}."""
    import cv2
    cv2.setNumThreads(1)
    import thermal_v3 as T3
    from stage3_v2 import base_set
    p = job["pseudo"]
    key, stem, domain = job["key"], job["stem"], job["domain"]
    cd = job["cands"]
    img = {"key": key, "stem": stem, "domain": domain, "pl_fold": int(V.pl_fold(stem)), "ready": False,
           "n_modules": 0, "n_pos": 0, "n_pos_v0": 0, "n_hardneg": 0, "n_amb": 0, "cover_iou": 0.0, "mean_vote": 0.0,
           "n_cands": int(len(cd)), "n_pos_v0_required": 0, "n_pos_v0_ignored": 0}
    if not len(cd):
        return {"image": img, "rows": []}
    quads = [C.poly_from_json(s) for s in cd["poly"]]
    c = {"min_vote": BASE_MIN_VOTE, "min_fold_frac": 0.5, "min_mask_frac": float(p["ready"]["min_mask_frac"]),
         "nms_iou": BASE_NMS_IOU}
    keep, how = base_set(quads, cd["f_vote"].to_numpy(), cd["f_conf_max"].to_numpy(), cd["mask_frac"].to_numpy(),
                         cd["cand_id"].to_numpy(), c, vote_fold=cd["f_vote_fold"].to_numpy(),
                         fold_frac=cd["f_fold_frac"].to_numpy())
    if how != "filtered" or not keep:
        return {"image": img, "rows": []}                   # no candidate passes the eligibility: nothing to label
    K = cd.iloc[keep].reset_index(drop=True)
    kq = [quads[i] for i in keep]
    try:
        feats = T3.features_for_set("test", stem, "orig", kq)
        lev = T3.ecdf_levels(feats, domain, "test")
    except Exception as e:
        raise RuntimeError(f"s2v2_pseudo: thermal_v3 features failed for {key}: {type(e).__name__}: {e}") from e
    dfK = pd.DataFrame({"cand_id_r1": K["cand_id"].to_numpy(np.int64), "poly": K["poly"].to_numpy(),
                        "f_vote": K["f_vote"].to_numpy(np.float64)})
    for col in DET_COLS:
        dfK[col] = K[col].to_numpy(np.float64)
    dfK["v0_hit"] = hit_flags(kq, job["v0"], float(p["pos"].get("v0_iou", V0_IOU)))
    dfK["probeb_hit"] = hit_flags(kq, job["probeb"], float(p["neg"]["probeb_iou"]))
    for col in ("v3_zmax", "v3_zknn_d99", "v3_zknn_d90", "v3_d95_n", "v3_d99_n", "v3_hot_excess"):
        dfK[col] = feats[col].to_numpy(np.float64)
    dfK["u3"] = lev["u3"].to_numpy(np.float64)
    dfK["v3_score"] = lev["v3_score"].to_numpy(np.float64)
    dfK["v3_rank"] = heat_rank(dfK["v3_score"])
    dfK["pl_kind"] = classify_modules(dfK, domain, p)
    cov = cover_iou(kq, V.load_mask("test", "IR", stem))
    ready = image_ready(dfK, cd, cov, p)
    kinds = dfK["pl_kind"].to_numpy()
    # n_pos under both settings of the v0 requirement (reported in the summary, D18)
    alt = {}
    for name, flag in (("n_pos_v0_required", True), ("n_pos_v0_ignored", False)):
        q = V.deep_merge(p, {"pos": {"require_v0": {domain: flag}}})
        alt[name] = int((classify_modules(dfK, domain, q) == "pos").sum())
    img.update(ready=bool(ready), n_modules=int(len(dfK)), n_pos=int((kinds == "pos").sum()),
               n_pos_v0=int(((kinds == "pos") & dfK["v0_hit"].to_numpy()).sum()),
               n_hardneg=int((kinds == "hardneg").sum()), n_amb=int((kinds == "amb").sum()),
               cover_iou=float(cov), mean_vote=float(dfK["f_vote"].mean()), **alt)
    dfK["key"], dfK["stem"], dfK["domain"] = key, stem, domain
    dfK["pl_fold"] = img["pl_fold"]
    dfK["label"] = [LABEL_OF[k] for k in kinds]
    dfK["image_ready"] = bool(ready)
    return {"image": img, "rows": dfK.to_dict("records")}


# ============================================================================ driver
def r1_candidates_path():
    return V.tbl("test", "candidates", 1)


def _hotspots(sub: dict, keys: list) -> dict:
    return {k: [o["points"] for o in sub.get(k, []) if o.get("label") == "hotspot"] for k in keys}


def test_keys() -> list:
    return [C.key_of("test", "IR", s) for s in V.test_stems()]


def _file_sig(p) -> list:
    st = p.stat()
    return [p.name, int(st.st_size), int(st.st_mtime_ns)]


def signature() -> str:
    import thermal_v3 as T3
    blob = {"v": VERSION, "cands": _file_sig(r1_candidates_path()), "ecdf": _file_sig(T3.ecdf_path()),
            "v0": _file_sig(V.inh("v0_official_sub.json")), "probeb": _file_sig(V.inh("v1_subs/probeB.json")),
            "pseudo": V.cfg()["stage2"]["pseudo"], "thermal": V.cfg()["stage1"]["thermal_v3"], "keys": test_keys()}
    return hashlib.sha1(json.dumps(blob, sort_keys=True, default=str).encode()).hexdigest()


def outputs() -> dict:
    d = V.PL_DIR
    return {"rows": d / "pseudo_labels_ir.parquet", "images": d / "images.parquet", "summary": d / "summary.json",
            "vis": d / "vis"}


def typed_rows(rows: list) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=ROW_COLS)
    for c in ROW_COLS:
        if c in ("pl_fold", "cand_id_r1", "v3_rank"):
            df[c] = df[c].astype("int64")
        elif c in ("image_ready", "used_det", "v0_hit", "probeb_hit"):
            df[c] = df[c].astype(bool)
        elif c in ("key", "stem", "domain", "poly", "label", "pl_kind"):
            df[c] = df[c].astype(object).where(df[c].notna(), None)
        else:
            df[c] = df[c].astype("float64")
    return df.sort_values(["key", "cand_id_r1"], kind="stable").reset_index(drop=True)


def typed_images(recs: list) -> pd.DataFrame:
    df = pd.DataFrame(recs)
    for c in IMG_COLS:
        if c not in df.columns:
            raise KeyError(f"images table lacks column {c}")
    df = df[IMG_COLS].copy()
    for c in IMG_COLS:
        if c in ("key", "stem", "domain"):
            df[c] = df[c].astype(object)
        elif c in ("ready", "used_det", "eligible"):
            df[c] = df[c].astype(bool)
        elif c in ("cover_iou", "mean_vote", "amb_frac"):
            df[c] = df[c].astype("float64")
        else:
            df[c] = df[c].astype("int64")
    return df.sort_values("key", kind="stable").reset_index(drop=True)


def summarize(images: pd.DataFrame, rows: pd.DataFrame, cfg: dict, sig: str) -> dict:
    p = pcfg(cfg)
    per = {}
    for dom in ("IR_gray", "IR_pseudo"):
        im, rw = images[images["domain"] == dom], rows[rows["domain"] == dom]
        n = int(len(im))
        per[dom] = {"n_images": n, "ready": int(im["ready"].sum()),
                    "ready_rate": round(float(im["ready"].mean()), 4) if n else None,
                    "eligible": int(im["eligible"].sum()), "used_det": int(im["used_det"].sum()),
                    "n_modules": int(im["n_modules"].sum()), "n_pos": int(im["n_pos"].sum()),
                    "n_pos_v0": int(im["n_pos_v0"].sum()), "n_pos_v0_required": int(im["n_pos_v0_required"].sum()),
                    "n_pos_v0_ignored": int(im["n_pos_v0_ignored"].sum()), "n_hardneg": int(im["n_hardneg"].sum()),
                    "n_amb": int(im["n_amb"].sum()),
                    "images_with_pos": int((im["n_pos"] > 0).sum()),
                    "images_with_hardneg": int((im["n_hardneg"] > 0).sum()),
                    "rows": {k: int((rw["pl_kind"] == k).sum()) for k in KINDS},
                    "rows_used_det": {k: int(((rw["pl_kind"] == k) & rw["used_det"]).sum()) for k in KINDS},
                    "cover_iou_p50": round(float(im["cover_iou"].median()), 4) if n else None,
                    "mean_vote_p50": round(float(im["mean_vote"].median()), 4) if n else None}
    n_pos = int(images["n_pos"].sum())
    skip = r2_skip(images, cfg)
    warnings = []
    if n_pos < int(p["min_pos_warn"]):
        warnings.append(f"n_pos {n_pos} < min_pos_warn {p['min_pos_warn']}: the round-2 detectors and the v3 "
                        f"classifier get (almost) no pseudo-positive")
    if not bool(images["used_det"].any()):
        warnings.append("no test image qualifies as detector training data (used_det): round 2 = round-1 composition")
    if skip:
        warnings.append(f"r2_skip: {per['IR_pseudo']['used_det']} pseudo-colour images with used_det < "
                        f"min_images_pseudo {p['min_images_pseudo']} -> round 2 keeps the round-1 detector weights")
    return {"signature": sig, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": V.SMOKE,
            "n_images": int(len(images)), "n_rows": int(len(rows)), "per_domain": per,
            "used_det_images": {d: per[d]["used_det"] for d in per}, "n_pos": n_pos,
            "n_pos_by_domain": {d: {"with_v0_required": per[d]["n_pos_v0_required"],
                                    "without_v0_required": per[d]["n_pos_v0_ignored"],
                                    "as_configured": per[d]["n_pos"]} for d in per},
            "clf_pseudo_label_rows": {"pos": int((rows["pl_kind"] == "pos").sum()),
                                      "hardneg": int((rows["pl_kind"] == "hardneg").sum())},
            "thresholds": p, "r2_skip": bool(skip), "min_images_pseudo": int(p["min_images_pseudo"]),
            "warnings": warnings}


def write_vis(images: pd.DataFrame, rows: pd.DataFrame, n: int, seed: int) -> int:
    """`n` overlays: images with pos / hardneg modules first (most first), then seeded random ready images."""
    import cv2
    vis = outputs()["vis"]
    V.guard_write(vis).mkdir(parents=True, exist_ok=True)
    for old in vis.glob("*.jpg"):
        old.unlink()
    have = set(rows["stem"])
    im = images[images["stem"].isin(have)]
    first = im[(im["n_pos"] + im["n_hardneg"]) > 0].sort_values(["n_pos", "n_hardneg", "stem"],
                                                                ascending=[False, False, True])["stem"].tolist()
    rest = sorted(set(im["stem"]) - set(first))
    rng = np.random.default_rng([int(seed), 64])
    rest = [rest[i] for i in rng.permutation(len(rest))]
    pick = first[:max(n // 2, 0)]                         # half of the budget for the labelled images ...
    pick += rest[:max(n - len(pick), 0)]                    # ... the rest random, topped up with labelled ones
    pick += first[len(first[:max(n // 2, 0)]):][:max(n - len(pick), 0)]
    by_stem = dict(tuple(rows.groupby("stem", sort=False)))
    for stem in pick:
        img = np.ascontiguousarray(C.read_rgb(C.raw_path("test", "IR", stem)))
        g = by_stem[stem]
        for kind in ("panel", "amb", "hardneg", "pos"):       # the rare kinds are drawn last (on top)
            qs = [np.round(C.poly_from_json(p)).astype(np.int32) for p in g.loc[g["pl_kind"] == kind, "poly"]]
            if qs:
                cv2.polylines(img, qs, True, COLORS[kind], 2 if kind in ("pos", "hardneg") else 1, cv2.LINE_AA)
        r = im[im["stem"] == stem].iloc[0]
        txt = (f"{stem} {r['domain']} ready={int(r['ready'])} used={int(r['used_det'])} pos={int(r['n_pos'])} "
               f"hn={int(r['n_hardneg'])} amb={int(r['n_amb'])}")
        cv2.putText(img, txt, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        V.imwrite(vis / f"{stem}.jpg", img, quality=90)
    return len(pick)


def run(force: bool = False, workers: int = 8) -> dict:
    out = outputs()
    cfg = V.cfg()
    p = pcfg(cfg)
    cpath = r1_candidates_path()
    if not cpath.exists():
        raise FileNotFoundError(f"{cpath} missing - produced by step {V.producer_of(cpath)} "
                                f"(python src/s2v2_candidates.py --round 1 --mods IR --which oof,test --views orig "
                                f"--steps fuse)")
    sig = signature()
    if (not force and all(out[k].exists() for k in ("rows", "images", "summary"))
            and V.read_json(out["summary"]).get("signature") == sig):
        log(f"{out['summary']} is up to date -> reuse")
        return V.read_json(out["summary"])
    flag = V.LOGS / "STAGE_2.DONE"
    if not V.SMOKE and flag.exists():
        V.guard_write(flag).unlink()                        # round 2 depends on these labels: the stage is not done
        log(f"removed {flag} (pseudo-labels are being rebuilt)")
    if out["summary"].exists():
        V.guard_write(out["summary"]).unlink()              # completion marker first
    cands = V.load_df(cpath)
    need = ["key", "mod", "view", "cand_id", "poly", "f_vote", "f_vote_fold", "f_fold_frac", "f_conf_max",
            "mask_frac"] + DET_COLS
    _need(cands, need, str(cpath))
    cands = cands[(cands["mod"] == "IR") & (cands["view"] == "orig")][need]
    keys = test_keys()
    extra = sorted(set(cands["key"]) - set(keys))
    if extra:
        raise ValueError(f"{cpath}: {len(extra)} keys are not test IR images of this run, e.g. {extra[:3]} "
                         f"(pseudo-labels are built from TEST images only)")
    v0 = _hotspots(V.read_json(V.inh("v0_official_sub.json")), keys)
    pb = _hotspots(V.read_json(V.inh("v1_subs/probeB.json")), keys)
    groups = dict(tuple(cands.groupby("key", sort=False)))
    empty = cands.iloc[:0]
    jobs = []
    for key in keys:
        g = groups.get(key, empty).sort_values("cand_id", kind="stable").reset_index(drop=True)
        jobs.append({"key": key, "stem": C.parse_key(key)[2], "domain": V.domain_of(key, "orig"), "cands": g,
                     "v0": v0[key], "probeb": pb[key], "pseudo": p})
    with V.timed("stage2v2/pseudo"):
        if workers <= 1 or len(jobs) < 4:
            res = [process_image(j) for j in jobs]
        else:
            with V.pool(min(workers, len(jobs))) as ex:
                res = list(ex.imap(process_image, jobs, chunksize=4))
    images = select_used_det(pd.DataFrame([r["image"] for r in res]), cfg)
    used = dict(zip(images["key"], images["used_det"]))
    rows = []
    for r in res:
        ready = r["image"]["ready"]
        for row in r["rows"]:
            if ready or row["pl_kind"] in ("pos", "hardneg"):
                row["used_det"] = bool(used[row["key"]])
                rows.append(row)
    images, rows = typed_images(images.to_dict("records")), typed_rows(rows)
    bad = rows[(rows["pl_kind"] == "amb") != rows["label"].isna()]
    if len(bad):
        raise AssertionError(f"s2v2_pseudo: {len(bad)} rows violate 'label is null exactly for amb'")
    V.save_df(rows, out["rows"])
    V.save_df(images, out["images"])
    n_vis = write_vis(images, rows, int(p.get("vis_n", 0)), int(cfg.get("seed", 2026)))
    summ = summarize(images, rows, cfg, sig)
    summ["n_vis"] = n_vis
    V.write_json(out["summary"], summ)
    for w in summ["warnings"]:
        log(f"WARN {w}")
    log(f"{len(images)} test IR images, {len(rows)} module rows -> {V.PL_DIR}")
    log(json.dumps({d: {k: v[k] for k in ("n_images", "ready", "eligible", "used_det", "n_pos", "n_pos_v0",
                                           "n_hardneg", "n_amb")} for d, v in summ["per_domain"].items()}))
    log(f"r2_skip = {summ['r2_skip']}")
    return summ


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="recompute even when the outputs are up to date")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    import os
    w = args.workers or int(V.cfg()["stage2"]["candidates"].get("workers", 16))
    run(args.force, max(1, min(int(w), os.cpu_count() or 4)))


if __name__ == "__main__":
    main()
    sys.exit(0)
