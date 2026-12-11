# -*- coding: utf-8 -*-
"""Stage 3a (PLAN.md strategy 3): perspective-rectified module crops + cross-module context features.

    python src/stage3_crops.py                          # all sets, both modalities (resumable, CPU only)
    python src/stage3_crops.py --steps gt,aug           # train GT crops + augmentation sets (no Stage-2 needed)
    python src/stage3_crops.py --steps oof,test         # Stage-2 candidate crops (needs {oof,test_preds}/candidates.parquet)
    python src/stage3_crops.py --steps v2               # thermal_v2 tabular features of every crop set (needs candidates)
    AICUP_SMOKE=1 AICUP_PLAN=~/aicup/plan_v1_smoke_s3 python src/stage3_crops.py --folds 0   # smoke (auto 'fake' step)

Steps (per modality; a set is skipped when its {set}_{MOD}.json meta exists unless --force):
  fake  SMOKE ONLY: stage3_make_fake_candidates() writes synthetic oof/candidates.parquet (GT quads + corner jitter +
        false boxes, with gt_* columns) and test_preds/candidates.parquet (quad_from_mask of mask components) into
        the private smoke tree, following SCHEMAS.md.
  gt    every train GT object (all labels), rectified from the stage-1 normalised image
        (EO cache/eo_glare_norm RGB, IR cache/ir_thermal_norm [gray, rise, grad]).
  aug   IR 'rt'   : every train IR image re-rendered through a random thermal palette + JPEG and inverted back
                    (preproc.colormap_roundtrip on cache/ir_gray -> ir_thermal3) -> crops of all its GT objects;
        EO 'glare': synthetic specular glare (preproc.synth_glare inside the module's mask) painted on the RAW image
                    for up to glare_per_image normal modules of selected images (all G05-G12 images first), then the
                    full eo_glare_norm path (= test-time path) -> crops of the painted modules (hard negatives).
  oof   Stage-2 OOF candidates of train images (targets from our own IoU matching against GT:
        target 1 = IoU >= 0.5 with an anomaly GT, -1 = ambiguous (ambiguous_iou <= IoU < 0.5), else 0).
  test  Stage-2 test candidates.
  v2    thermal_v2 「末端亮點 v2」 + hot-region geometry (IR) / relative brightness + highlight (EO) features of every row
        of every set -> {set}_{MOD}.v2.parquet (key `row`) + .v2.json (signature: crop set, candidates file, v2 config,
        thermal_v2/stage3_v2 sources; stale tables are recomputed).  One job per image computes all its rows at once on
        the image the crop was cut from (IR: cache/ir_gray, or the SAME colormap round-tripped gray for 'rt'; EO: RAW
        rgb, or the SAME glare-painted RAW for 'glare'; re-rendering is checked bit-exact against the stored crop).
        Module set = the image's de-duplicated Stage-2 candidates with the row's own quad swapped in (stage3_v2.py).

Index parquet columns (one row per crop; `row` = position in the .npy memmap):
  key, split, mod, stem, source ('gt'|'cand'), aug ('none'|'colormap_rt'|'glare'), cand_id, gt_idx, label,
  target (1/0/-1), cause (cluster id of the anomaly, else None), group, fold, poly (quad JSON, original pixels),
  best_iou, best_gt_idx, best_label, anom_iou, [cand: all f_* detector features, match_gt_idx/gt_iou/gt_label/
  gt_cause as delivered by Stage 2], st_* raw module stats, med_* per-image medians, ctx_* context features.
v2 table columns: row, thermal_v2 FEATURE_COLS_{IR|EO}, IR v2_peak / v2_p50 / tv_hot_thr / v2_score, EO tv_eo_mean_L /
  tv_eo_std_L / tv_eo_den, tv_mode ('base'|'replace'|'add'|'gt_fallback'), tv_n_set (|module set|), tv_rep_iou.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import preproc as P  # noqa: E402
import stage3_common as S  # noqa: E402
import stage3_v2 as V2  # noqa: E402
import thermal_v2 as TV  # noqa: E402

CAND_SCHEMA = ["key", "split", "mod", "stem", "cand_id", "poly", "n_src", "n_src_total", "f_vote", "f_panel_seg",
               "f_panel_obb", "f_anom_seg", "f_anom_obb", "f_max_panel", "f_max_anom", "area", "aspect",
               "rel_area", "mask_frac", "corner_std"]
CAND_OOF_EXTRA = ["gt_idx", "gt_iou", "gt_label", "gt_cause"]


# ============================================================================ helpers
def _gt_causes() -> dict:
    import reasonbank as R
    return R.gt_with_causes(C.load_gt())


def _quads_of(objs) -> list:
    return [C.quad_from_points(o["points"]) for o in objs]


def _match(cands: list, gquads: list, glabels: list, gcauses: list, anom: str) -> list:
    """For each candidate quad: (best_iou, best_gt_idx, best_label, anom_iou, anom_cause)."""
    from shapely import STRtree
    G = [C.to_shapely(q) for q in gquads]
    tree = STRtree(G) if G else None
    out = []
    for q in cands:
        pg = C.to_shapely(q)
        best, bi, an, ac = 0.0, -1, 0.0, None
        if tree is not None and not pg.is_empty:
            for j in tree.query(pg, predicate="intersects"):
                j = int(j)
                inter = pg.intersection(G[j]).area
                u = pg.area + G[j].area - inter
                v = inter / u if u > 0 else 0.0
                if v > best:
                    best, bi = v, j
                if glabels[j] == anom and v > an:
                    an, ac = v, gcauses[j]
        out.append((best, bi, glabels[bi] if bi >= 0 else None, an, ac))
    return out


def quad_mask_frac(mask: np.ndarray, quad) -> float:
    """Fraction of the quad's raster that is non-black foreground."""
    q = np.asarray(quad, np.float64)
    x0, y0 = np.floor(q.min(axis=0)).astype(int)
    x1, y1 = np.ceil(q.max(axis=0)).astype(int) + 1
    H, W = mask.shape
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    can = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(can, [np.round(q - [x0, y0]).astype(np.int32)], 1)
    n = int(can.sum())
    return float((mask[y0:y1, x0:x1] & (can > 0)).sum() / n) if n else 0.0


# ============================================================================ smoke-only fake candidates
def _fake_feats(kind: str, rng: np.random.Generator) -> dict:
    """Synthetic detector evidence: real modules get high panel / anomaly votes, false boxes low ones,
    plus a few detector false positives (anomaly conf on normal modules)."""
    if kind == "anom":
        a_seg, a_obb = (rng.beta(5, 2, 2) if rng.random() < 0.9 else rng.beta(1.5, 6, 2))
        p_seg, p_obb = rng.beta(2, 5, 2)
        n_src = int(rng.integers(3, 5))
    elif kind == "panel":
        p_seg, p_obb = rng.beta(8, 2, 2)
        a_seg, a_obb = (rng.beta(1.5, 6, 2) if rng.random() < 0.03 else (0.0, 0.0))
        n_src = int(rng.integers(3, 5))
    else:
        p_seg, p_obb = rng.beta(2, 6, 2)
        a_seg, a_obb = (rng.beta(1.5, 6, 2) if rng.random() < 0.05 else (0.0, 0.0))
        n_src = int(rng.integers(1, 3))
    return {"n_src": n_src, "n_src_total": 4, "f_vote": n_src / 4.0,
            "f_panel_seg": float(p_seg), "f_panel_obb": float(p_obb), "f_anom_seg": float(a_seg),
            "f_anom_obb": float(a_obb), "f_max_panel": float(min(1.0, max(p_seg, p_obb) + 0.02)),
            "f_max_anom": float(min(1.0, max(a_seg, a_obb) + (0.02 if max(a_seg, a_obb) > 0 else 0.0))),
            "corner_std": float(rng.uniform(0.0, 0.05))}


def _finish_cands(rows: list, mask: np.ndarray):
    if not rows:
        return rows
    areas = np.array([C.poly_area(r["_q"]) for r in rows])
    med = float(np.median(areas)) if len(areas) else 1.0
    for i, r in enumerate(rows):
        q = r.pop("_q")
        r.update(cand_id=i, poly=C.poly_to_json(C.order_quad(q)), area=float(areas[i]),
                 aspect=S.quad_aspect(C.order_quad(q)), rel_area=float(areas[i] / max(med, 1e-6)),
                 mask_frac=quad_mask_frac(mask, q))
    return rows


def stage3_make_fake_candidates(folds, force: bool = False):
    """SMOKE ONLY. Synthesise Stage-2-like candidate tables (SCHEMAS.md columns) from GT / masks:
    OOF  = GT quads with random corner jitter (sigma 1.5% of side, clipped at 4%), 4% missed modules,
           ~8% false boxes (straddling two modules / partial module / random same-size box) + gt_* matching;
    test = common.quad_from_mask of every connected mask component (area >= 30 px)."""
    if not C.SMOKE or C.PLAN.resolve() == C.PLAN_MAIN.resolve():
        raise RuntimeError("fake candidates are only allowed in a SMOKE run with a private AICUP_PLAN tree")
    if S.OOF_CANDS.exists() and S.TEST_CANDS.exists() and not force:
        print("[fake] candidates exist -> skip")
        return
    need = S.stems_needed(folds)
    rng = np.random.default_rng(S.seed() + 999)
    gtc = _gt_causes()
    oof_rows, test_rows = [], []
    for mod in C.MODS:
        anom = C.ANOM[mod]
        for stem in need["train"]:
            key = C.key_of("train", mod, stem)
            objs = gtc[key]
            mask = C.load_mask("train", mod, stem)
            gq = _quads_of(objs)
            rows = []
            for o, q in zip(objs, gq):
                if rng.random() < 0.04:
                    continue
                side = np.sqrt(max(C.poly_area(q), 1.0))
                qj = q + np.clip(rng.normal(0, 0.015 * side, (4, 2)), -0.04 * side, 0.04 * side)
                rows.append({"_q": qj, **_fake_feats("anom" if o["label"] == anom else "panel", rng)})
            n_false = int(rng.poisson(0.08 * len(objs))) + int(rng.random() < 0.5)
            ys, xs = np.nonzero(mask)
            for _ in range(n_false if gq else 0):
                q = gq[int(rng.integers(len(gq)))]
                m = int(rng.integers(3))
                if m == 0:                                    # straddles two neighbouring modules
                    e = (q[1] - q[0]) if rng.random() < 0.5 else (q[3] - q[0])
                    qf = q + 0.5 * e
                elif m == 1:                                  # partial module
                    c = q[int(rng.integers(4))]
                    qf = c + (q - c) * rng.uniform(0.35, 0.6)
                else:                                         # random same-size box on the foreground
                    j = int(rng.integers(len(ys))) if len(ys) else 0
                    ctr = np.array([xs[j], ys[j]], float) if len(ys) else q.mean(axis=0)
                    qf = q - q.mean(axis=0) + ctr
                rows.append({"_q": qf, **_fake_feats("false", rng)})
            rows = _finish_cands(rows, mask)
            if rows:
                mt = _match([C.poly_from_json(r["poly"]) for r in rows], gq, [o["label"] for o in objs],
                            [o.get("cause") for o in objs], anom)
                for r, (b, bi, bl, _, _) in zip(rows, mt):
                    ok = b >= 0.1
                    r.update(gt_idx=bi if ok else -1, gt_iou=float(b), gt_label=bl if ok else None,
                             gt_cause=(objs[bi].get("cause") if ok and bl == anom else None))
            for r in rows:
                r.update(key=key, split="train", mod=mod, stem=stem)
            oof_rows += rows
        for stem in need["test"]:
            key = C.key_of("test", mod, stem)
            mask = C.load_mask("test", mod, stem)
            n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
            rows = []
            for j in range(1, n):
                if st[j, cv2.CC_STAT_AREA] < 30:
                    continue
                q = C.quad_from_mask(lab == j)
                if q is not None:
                    rows.append({"_q": q, **_fake_feats("panel", rng)})
            rows = _finish_cands(rows, mask)
            for r in rows:
                r.update(key=key, split="test", mod=mod, stem=stem)
            test_rows += rows
    oof = pd.DataFrame(oof_rows)[CAND_SCHEMA + CAND_OOF_EXTRA]
    test = pd.DataFrame(test_rows)[CAND_SCHEMA]
    C.save_df(oof, S.OOF_CANDS)
    C.save_df(test, S.TEST_CANDS)
    print(f"[fake] wrote {len(oof)} OOF / {len(test)} test fake candidates -> {S.OOF_CANDS.parent}, "
          f"{S.TEST_CANDS.parent}")


# ============================================================================ record tables
def gt_frame(mod: str, stems: list) -> pd.DataFrame:
    gtc = _gt_causes()
    G, fo = C.groups(), C.fold_of()
    anom = C.ANOM[mod]
    rows = []
    for stem in stems:
        key = C.key_of("train", mod, stem)
        for i, o in enumerate(gtc[key]):
            q = C.quad_from_points(o["points"])
            is_a = o["label"] == anom
            rows.append({"key": key, "split": "train", "mod": mod, "stem": stem, "source": "gt", "aug": "none",
                         "cand_id": -1, "gt_idx": i, "label": o["label"], "target": int(is_a),
                         "cause": o.get("cause") if is_a else None, "group": G[stem], "fold": int(fo[stem]),
                         "poly": C.poly_to_json(q), "best_iou": 1.0, "best_gt_idx": i, "best_label": o["label"],
                         "anom_iou": 1.0 if is_a else 0.0})
    return pd.DataFrame(rows)


def cand_frame(mod: str, split: str, stems: list) -> pd.DataFrame:
    src = S.OOF_CANDS if split == "train" else S.TEST_CANDS
    if not src.exists():
        raise FileNotFoundError(f"{src} missing - Stage 2 candidates required (smoke: --steps fake)")
    df = C.load_df(src)
    df = df[(df["mod"] == mod) & (df["stem"].isin(set(stems)))].copy()
    df = df.sort_values(["key", "cand_id"]).reset_index(drop=True)
    df["poly"] = [C.poly_to_json(C.order_quad(C.poly_from_json(p))) for p in df["poly"]]
    df = df.rename(columns={"gt_idx": "match_gt_idx"})
    G, fo = C.groups(), C.fold_of()
    df["source"], df["aug"], df["gt_idx"] = "cand", "none", -1
    df["group"] = [G.get(s, "") if split == "train" else "" for s in df["stem"]]
    df["fold"] = [int(fo[s]) if split == "train" else -1 for s in df["stem"]]
    if split == "test":
        for c, v in (("label", None), ("target", -1), ("cause", None), ("best_iou", np.nan), ("best_gt_idx", -1),
                     ("best_label", None), ("anom_iou", np.nan)):
            df[c] = v
        return df
    gtc = _gt_causes()
    amb = float(S.s3()["ambiguous_iou"])
    anom = C.ANOM[mod]
    res = {c: [] for c in ("best_iou", "best_gt_idx", "best_label", "anom_iou", "cause", "target", "label")}
    for key, sub in df.groupby("key", sort=False):
        objs = gtc[key]
        mt = _match([C.poly_from_json(p) for p in sub["poly"]], _quads_of(objs), [o["label"] for o in objs],
                    [o.get("cause") for o in objs], anom)
        for b, bi, bl, an, ac in mt:
            t = 1 if an >= 0.5 else (-1 if an >= amb else 0)
            res["best_iou"].append(b)
            res["best_gt_idx"].append(bi if b >= 0.1 else -1)
            res["best_label"].append(bl if b >= 0.1 else None)
            res["anom_iou"].append(an)
            res["cause"].append(ac if t == 1 else None)
            res["target"].append(t)
            res["label"].append(anom if t == 1 else ("solar_panel" if (b >= 0.5 and bl == "solar_panel") else "none"))
    # rows were appended in groupby order == sorted key order == df order
    for c, v in res.items():
        df[c] = v
    if "gt_label" in df.columns:
        s2 = ((df["gt_label"] == anom) & (df["gt_iou"] >= 0.5)).astype(int)
        mism = int(((s2 == 1) != (df["target"] == 1)).sum())
        print(f"[oof/{mod}] target mismatch vs Stage-2 gt_label/gt_iou: {mism} / {len(df)}")
    return df


# ============================================================================ worker
def _init_worker():
    cv2.setNumThreads(1)
    try:                                   # small numpy/BLAS ops only: keep every worker single-threaded
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass


def _ir_gray(split: str, stem: str) -> np.ndarray:
    pth = TV.ir_gray_path(split, stem)
    gray = cv2.imread(str(pth), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(pth)
    return gray


def render(mod: str, split: str, stem: str, mode: str, quads: list, seed: int, crop: bool = True,
           feat: bool = False) -> dict:
    """The image a crop set is cut from (and the image its thermal_v2 features are measured on), deterministic in
    (mode, quads, seed) so the crop job and the v2 job see identical pixels.
      EO norm : crop = cache/eo_glare_norm                           feat = RAW rgb
      EO glare: synthetic glare painted on the RAW image inside each quad's mask (in quad order, one rng)
                crop = eo_glare_norm(painted RAW)                    feat = painted RAW
      IR norm : crop = cache/ir_thermal_norm                         feat = cache/ir_gray
      IR rt   : g2 = colormap_roundtrip(cache/ir_gray)   crop = ir_thermal3(g2)   feat = g2 (SAME round trip)
    -> {'mask', 'crop' (or None), 'raw' (EO RAW, used by the ctx glare stat), 'feat' (or None)}"""
    mask = C.load_mask(split, mod, stem)
    out = {"mask": mask, "crop": None, "raw": None, "feat": None}
    if mod == "EO":
        raw = C.read_rgb(C.raw_path(split, "EO", stem))
        if mode == "glare":
            rng = np.random.default_rng(seed)
            for q in quads:
                mq = np.zeros(mask.shape, np.uint8)
                cv2.fillPoly(mq, [np.round(np.asarray(q, np.float64)).astype(np.int32)], 1)
                mm_ = mask & (mq > 0)
                if mm_.sum() >= 20:
                    # synth_glare zeroes everything outside the mask it is given -> composite the module back
                    raw = np.where(mm_[..., None], P.synth_glare(raw, mm_, rng), raw)
            if crop:
                out["crop"] = P.eo_glare_norm(raw, mask)
        elif crop:
            npth = C.norm_path(split, "EO", stem)
            if not npth.exists():
                raise FileNotFoundError(npth)
            out["crop"] = C.read_rgb(npth)
        out["raw"] = raw
        out["feat"] = raw if feat else None
        return out
    if mode == "rt":
        rc = S.s3()["rt"]
        rng = np.random.default_rng(seed)
        g2 = P.colormap_roundtrip(_ir_gray(split, stem), mask, rng, p_clip=float(rc["p_clip"]),
                                  p_ironbow=float(rc["p_ironbow"]))
        if crop:
            out["crop"] = P.ir_thermal3(g2, mask)
        out["feat"] = g2 if feat else None
        return out
    if crop:
        npth = C.norm_path(split, "IR", stem)
        if not npth.exists():
            raise FileNotFoundError(npth)
        out["crop"] = C.read_rgb(npth)
    if feat:
        out["feat"] = _ir_gray(split, stem)
    return out


def _job(job: dict):
    """Rectify all quads of one image into the shared memmap and return their module stats."""
    mod, Sz, pad = job["mod"], job["S"], job["pad"]
    quads = [np.asarray(q, np.float64) for q in job["quads"]]
    r = render(mod, job["split"], job["stem"], job["mode"], quads, job["seed"], crop=True)
    img, raw = r["crop"], r["raw"]
    mm = np.load(job["npy"], mmap_mode="r+")
    out = []
    for row, q in zip(job["rows"], quads):
        pc = S.rectify_padded(img, q, Sz, pad)
        mm[row] = pc
        st = S.module_stats(S.core_of(pc, Sz, pad), mod)
        st["area"] = C.poly_area(q)
        st["aspect"] = S.quad_aspect(q)
        if mod == "EO":
            st["glare_raw"] = S.raw_glare_frac(raw, q)
        out.append(st)
    mm.flush()
    del mm
    return job["rows"], out


def _v2_job(job: dict):
    """thermal_v2 features of all rows of one image (see stage3_v2.image_rows for the module-set rule)."""
    t0 = time.perf_counter()
    mod, mode = job["mod"], job["mode"]
    quads = [np.asarray(t["quad"], np.float64) for t in job["targets"]]
    check = mode in ("rt", "glare")
    r = render(mod, job["split"], job["stem"], mode, quads, job["seed"], crop=check, feat=True)
    if check:                          # the re-rendered image must be the one the stored crop was cut from
        mm = np.load(job["npy"], mmap_mode="r")
        ref = np.asarray(mm[job["rows"][0]])
        del mm
        if not np.array_equal(ref, S.rectify_padded(r["crop"], quads[0], job["S"], job["pad"])):
            raise RuntimeError(f"v2/{mode}: re-rendered {job['split']}/{mod}/{job['stem']} differs from the stored "
                               "crop (rendering not deterministic or crop set built with another config) - rebuild "
                               "the crop set with --force")
    base_q, base_ids, kind, how = V2.resolve_base(job["cands"], job["gt_quads"], job["cfg"])
    pos = {cid: i for i, cid in enumerate(base_ids)}
    targets = []
    for t, q in zip(job["targets"], quads):
        if kind == "cand":
            sp = pos.get(int(t["cand_id"]), -1) if int(t["cand_id"]) >= 0 else -1
        elif kind == "gt_fallback":
            sp = int(t["gt_idx"])
        else:
            sp = -1
        targets.append({"quad": q, "self_pos": sp})
    t1 = time.perf_counter()
    feats = V2.image_rows(mod, r["feat"], r["mask"], base_q, targets, job["cfg"], base_kind=kind)
    info = {"stem": job["stem"], "n_base": len(base_q), "kind": kind, "elig": how, "n_rows": len(targets),
            "load_s": t1 - t0, "feat_s": time.perf_counter() - t1}
    return job["rows"], feats, info


def build_set(name: str, mod: str, df: pd.DataFrame, mode: str, workers: int, med_from=None) -> pd.DataFrame:
    """Write {name}_{mod}.npy/.parquet/.json for the rows of df (one crop per row)."""
    paths = S.crop_paths(name, mod)
    Sz, pad, Pz = S.crop_geom(mod)
    df = df.sort_values(["key", "source", "gt_idx", "cand_id"]).reset_index(drop=True)
    df["row"] = np.arange(len(df), dtype=np.int64)
    N = len(df)
    tmp = paths["npy"].with_name(paths["npy"].stem + ".tmp.npy")
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(max(N, 1), Pz, Pz, 3))
    del mm
    jobs = []
    for (split, stem), sub in df.groupby(["split", "stem"], sort=True):
        jobs.append({"mod": mod, "split": split, "stem": stem, "mode": mode, "S": Sz, "pad": pad, "npy": str(tmp),
                     "rows": sub["row"].tolist(), "quads": [C.poly_from_json(p).tolist() for p in sub["poly"]],
                     "seed": S.stable_hash(S.seed(), name, mod, stem)})
    stats = [None] * N
    t0 = time.time()
    with C.timed(f"stage3/crops/{name}_{mod} ({N} crops, {len(jobs)} images)"):
        # 'spawn': the parent may already own an OpenCV thread pool (fake step / masks); forking it and then
        # calling cv2.setNumThreads in the child deadlocks.
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                 initializer=_init_worker) as ex:
            futs = [ex.submit(_job, j) for j in jobs]
            for k, f in enumerate(as_completed(futs)):
                rows, sts = f.result()
                for r, st in zip(rows, sts):
                    stats[r] = st
                if (k + 1) % 200 == 0:
                    print(f"   {name}_{mod}: {k + 1}/{len(jobs)} images  {time.time() - t0:.0f}s", flush=True)
    st = pd.DataFrame(stats)[S.STAT_KEYS[mod]].add_prefix("st_").astype(np.float32)
    df = pd.concat([df, st], axis=1)
    df = S.add_ctx_columns(df, mod, med_from=med_from)
    os.replace(tmp, paths["npy"])
    C.save_df(df, paths["index"])
    C.write_json(paths["meta"], {"set": name, "mod": mod, "n": N, "S": Sz, "pad": pad, "P": Pz,
                                 "n_images": len(jobs), "n_pos": int((df["target"] == 1).sum()),
                                 "sec": round(time.time() - t0, 1), "smoke": C.SMOKE,
                                 "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                 "ctx_cols": S.CTX_COLS[mod], "stems": sorted(df["stem"].unique().tolist())})
    print(f"[{name}_{mod}] {N} crops ({(df['target'] == 1).sum()} anomalies) {Pz}x{Pz} -> {paths['npy']} "
          f"({paths['npy'].stat().st_size / 2**30:.2f} GB)")
    return df


# ============================================================================ thermal_v2 tables
V2_MODE = {"gt": "norm", "oof": "norm", "test": "norm", "rt": "rt", "glare": "glare"}


def build_v2(name: str, mod: str, workers: int) -> pd.DataFrame:
    """{name}_{mod}.v2.parquet: thermal_v2 features of every row of a finished crop set (one job per image)."""
    paths = S.crop_paths(name, mod)
    idx = S.load_index(name, mod)
    if idx is None:
        raise RuntimeError(f"crop set {name}_{mod} missing")
    split = "test" if name == "test" else "train"
    cpath = S.cands_path_for(name)
    if not cpath.exists():
        raise FileNotFoundError(f"{cpath} missing - the thermal_v2 module sets are built from the Stage-2 candidates")
    sig = S.v2_signature(name, mod)
    cfg = dict(S.s3()["v2"])
    cands = C.load_df(cpath)
    cands = cands[(cands["mod"] == mod) & cands["stem"].isin(set(idx["stem"]))]
    by_stem = {st: V2.cand_arrays(g.sort_values("cand_id")) for st, g in cands.groupby("stem", sort=False)}
    gt = C.load_gt(mod) if split == "train" else {}
    Sz, pad, _ = S.crop_geom(mod)
    jobs = []
    for stem, sub in idx.sort_values("row").groupby("stem", sort=True):
        key = C.key_of(split, mod, stem)
        jobs.append({"mod": mod, "split": split, "stem": stem, "mode": V2_MODE[name], "S": Sz, "pad": pad,
                     "npy": str(paths["npy"]), "seed": S.stable_hash(S.seed(), name, mod, stem), "cfg": cfg,
                     "rows": sub["row"].tolist(),
                     "targets": [{"quad": C.poly_from_json(p).tolist(), "cand_id": int(ci), "gt_idx": int(gi)}
                                 for p, ci, gi in zip(sub["poly"], sub["cand_id"], sub["gt_idx"])],
                     "cands": by_stem.get(stem),
                     "gt_quads": [C.quad_from_points(o["points"]).tolist() for o in gt.get(key, [])] or None})
    # longest jobs first (cost ~ rows x module-set size) so the pool does not end on a dense G02/G06 image
    jobs.sort(key=lambda j: -len(j["targets"]) * (1 + len((j["cands"] or {}).get("quads", []))))
    N = len(idx)
    feats, infos = [None] * N, []
    t0 = time.time()
    with C.timed(f"stage3/v2/{name}_{mod} ({N} rows, {len(jobs)} images)"):
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                 initializer=_init_worker) as ex:
            futs = [ex.submit(_v2_job, j) for j in jobs]
            for k, f in enumerate(as_completed(futs)):
                rows, fs, info = f.result()
                for r, x in zip(rows, fs):
                    feats[r] = x
                infos.append(info)
                if (k + 1) % 200 == 0:
                    print(f"   v2 {name}_{mod}: {k + 1}/{len(jobs)} images  {time.time() - t0:.0f}s", flush=True)
    sec = time.time() - t0
    if any(x is None for x in feats):
        raise RuntimeError(f"v2 {name}_{mod}: {sum(x is None for x in feats)} rows without features")
    out = pd.DataFrame(feats)
    out.insert(0, "row", np.arange(N, dtype=np.int64))
    if mod == "IR":
        out["v2_score"] = V2.v2_score(out).astype(np.float64)
    num = [c for c in out.columns if c not in ("row", "tv_mode")]
    out[num] = out[num].astype(np.float64)
    out["tv_n_set"] = out["tv_n_set"].astype(np.int64)
    tmp = paths["v2"].with_name(paths["v2"].stem + ".tmp.parquet")
    C.save_df(out, tmp)
    os.replace(tmp, paths["v2"])
    inf = pd.DataFrame(infos)
    meta = {"set": name, "mod": mod, "n": N, "n_images": len(jobs), "sec": round(sec, 1),
            "cpu_sec": round(float(inf["load_s"].sum() + inf["feat_s"].sum()), 1),
            "feat_cpu_sec": round(float(inf["feat_s"].sum()), 1), "workers": workers,
            "tv_mode": {k: int(v) for k, v in out["tv_mode"].value_counts().items()},
            "base_kind": {k: int(v) for k, v in inf["kind"].value_counts().items()},
            "base_eligibility": {k: int(v) for k, v in inf["elig"].value_counts().items()},
            "n_set_median": float(out["tv_n_set"].median()), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "signature": json.loads(S.jdump(sig)), "src_md5": S.v2_src_md5()}
    C.write_json(paths["v2meta"], meta)
    print(f"[v2 {name}_{mod}] {N} rows / {len(jobs)} images in {sec:.1f}s (cpu {meta['cpu_sec']}s) modes "
          f"{meta['tv_mode']} base {meta['base_kind']}")
    return out


# ============================================================================ glare selection
def glare_frame(gt_idx_df: pd.DataFrame) -> pd.DataFrame:
    """Normal EO GT modules that receive synthetic glare: G05-G12 images first, then the rest (random)."""
    c = S.s3()
    rng = np.random.default_rng(S.seed() + 31)
    elig = gt_idx_df[(gt_idx_df["target"] == 0) & (gt_idx_df["st_area"] >= float(c["glare_min_area"]))]
    per = int(c["glare_per_image"])
    total = int(c["glare_crops"])
    keys = elig["key"].unique().tolist()
    G = C.groups()
    hard = [k for k in keys if G.get(C.parse_key(k)[2]) in S.NORMAL_GROUPS]
    rest = [k for k in keys if k not in set(hard)]
    order = list(rng.permutation(hard)) + list(rng.permutation(rest))
    picks, n = [], 0
    by_key = {k: sub for k, sub in elig.groupby("key")}
    for k in order:
        if n >= total:
            break
        sub = by_key[k]
        m = min(per, len(sub), total - n)
        picks.append(sub.iloc[rng.choice(len(sub), m, replace=False)])
        n += m
    if not picks:
        return elig.iloc[:0].copy()
    g = pd.concat(picks, ignore_index=True)
    keep = [c for c in g.columns if not (c.startswith("st_") or c.startswith("med_") or c.startswith("ctx_")
                                          or c in ("row", "set"))]
    g = g[keep].copy()
    g["aug"] = "glare"
    return g


# ============================================================================ main
def _covers(set_name: str, mod: str, stems: list) -> bool:
    """Smoke: an existing set must contain every stem the requested folds need (full runs: always all)."""
    if not C.SMOKE:
        return True
    meta = json.loads(S.crop_paths(set_name, mod)["meta"].read_text())
    return set(stems) <= set(meta.get("stems", []))


def _cand_stems(split: str, mod: str) -> set:
    """Stems that have at least one Stage-2 candidate of `mod` (a candidate crop set can only cover these)."""
    src = S.OOF_CANDS if split == "train" else S.TEST_CANDS
    if not src.exists():
        return set()
    df = pd.read_parquet(src, columns=["mod", "stem"])
    return set(df.loc[df["mod"] == mod, "stem"].unique())


def _cands_cover(need: dict) -> bool:
    if not (S.OOF_CANDS.exists() and S.TEST_CANDS.exists()):
        return False
    have_tr = set(C.load_df(S.OOF_CANDS)["stem"].unique())
    have_te = set(C.load_df(S.TEST_CANDS)["stem"].unique())
    return set(need["train"]) <= have_tr and set(need["test"]) <= have_te


def _real_cands_present() -> bool:
    """Both candidate tables exist and were written by Stage 2 (stage2_candidates adds f_conf_max; the stage-3 fake
    tables only carry the SCHEMAS.md base columns)."""
    import pyarrow.parquet as pq
    if not (S.OOF_CANDS.exists() and S.TEST_CANDS.exists()):
        return False
    return all("f_conf_max" in pq.read_schema(p).names for p in (S.OOF_CANDS, S.TEST_CANDS))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", default="gt,aug,oof,test,v2")
    ap.add_argument("--mods", default="EO,IR")
    ap.add_argument("--folds", default="0,1,2,3,4", help="smoke: crops only for these folds' stems")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=int(S.s3()["crop_workers"]))
    args = ap.parse_args()
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    mods = [m.strip().upper() for m in args.mods.split(",") if m.strip()]
    folds = [int(f) for f in args.folds.split(",") if f.strip()]
    C.seed_everything(S.seed())
    need = S.stems_needed(folds)
    # SMOKE: synthesise candidates only when asked (--steps fake) or when no candidate tables exist and the
    # candidate-dependent steps were requested.  Real Stage-2 candidates (integrated run_v1.sh smoke) are never
    # overwritten: in a smoke run they legitimately cover only the stems of the folds whose detectors were run.
    want_cands = bool({"oof", "test", "v2"} & set(steps))
    if C.SMOKE and ("fake" in steps or (want_cands and not _real_cands_present() and not _cands_cover(need))):
        with C.timed("stage3/fake_candidates"):
            stage3_make_fake_candidates(folds, force=(args.force and "fake" in steps) or not _cands_cover(need))
    elif C.SMOKE and want_cands and not _cands_cover(need):
        print("[stage3_crops] real Stage-2 candidates cover only part of the smoke stems -> candidate crop sets use "
              "the covered stems (no fake candidates)")
    summary = {}
    for mod in mods:
        def fresh(name):            # set exists, covers the requested stems and no --force
            if name == "test":
                stems = sorted(set(need["test"]) & _cand_stems("test", mod)) if C.SMOKE else need["test"]
            elif name == "oof":
                stems = sorted(set(need["train"]) & _cand_stems("train", mod)) if C.SMOKE else need["train"]
            else:
                stems = [] if name == "glare" else need["train"]
            return S.set_done(name, mod) and not args.force and _covers(name, mod, stems)
        if "gt" in steps:
            if fresh("gt"):
                print(f"[gt_{mod}] exists -> skip")
            else:
                build_set("gt", mod, gt_frame(mod, need["train"]), "norm", args.workers)
        if "aug" in steps:
            name = "rt" if mod == "IR" else "glare"
            if fresh(name):
                print(f"[{name}_{mod}] exists -> skip")
            elif mod == "IR":
                build_set("rt", mod, gt_frame(mod, need["train"]).assign(aug="colormap_rt"), "rt", args.workers)
            else:
                gidx = S.load_index("gt", mod)
                if gidx is None:
                    raise RuntimeError("glare set needs the gt set first (--steps gt,aug)")
                build_set("glare", mod, glare_frame(gidx), "glare", args.workers,
                          med_from=gidx[["key"] + [f"med_{k}" for k in S.MED_KEYS[mod]]])
        for step, split in (("oof", "train"), ("test", "test")):
            if step not in steps:
                continue
            if fresh(step):
                print(f"[{step}_{mod}] exists -> skip")
                continue
            build_set(step, mod, cand_frame(mod, split, need[split]), "norm", args.workers)
        if "v2" in steps:
            for name in S.sets_for(mod):
                if not S.set_done(name, mod):
                    print(f"[v2 {name}_{mod}] crop set missing -> skip")
                elif S.v2_done(name, mod) and not args.force:
                    print(f"[v2 {name}_{mod}] up to date -> skip")
                else:
                    build_v2(name, mod, args.workers)
        summary[mod] = {s: (json.loads(S.crop_paths(s, mod)["meta"].read_text()) if S.set_done(s, mod) else None)
                        for s in S.sets_for(mod)}
    v2_ok = all(S.v2_done(s, m) for m in C.MODS for s in S.sets_for(m))
    if not C.SMOKE and v2_ok and all(S.set_done(s, m) for m in C.MODS for s in S.sets_for(m)):
        C.mark_done("STAGE_3_CROPS", {m: {s: (v or {}).get("n") for s, v in d.items()} for m, d in summary.items()})
    print(json.dumps({m: {s: [(v or {}).get("n"), S.v2_done(s, m)] for s, v in d.items()} for m, d in summary.items()},
                     indent=1))


if __name__ == "__main__":
    main()
