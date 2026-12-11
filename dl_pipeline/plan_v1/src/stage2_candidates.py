# -*- coding: utf-8 -*-
"""Stage 2c (PLAN.md strategies 2 + 4 inputs): fuse raw detector polygons into module candidates + diagnostics.

    python src/stage2_candidates.py                         # fuse oof+test for EO,IR, then the report
    python src/stage2_candidates.py --mods EO --which oof --steps fuse
    python src/stage2_candidates.py --steps report
    python src/stage2_candidates.py --selftest              # synthetic check of the fusion (no models needed)

Inputs: oof/det_raw_polys.parquet, test_preds/det_raw_polys.parquet (stage2_detect), the per-model part files
(to know which (fold, arch) sources exist), cache/masks, GT (OOF matching).

Fusion (per image, label-agnostic geometry): every raw quad of every source (fold x arch x tta; OOF: the image's
fold model only -> 4 sources, test: all folds -> 20) and every class is visited in descending conf order and joins
the existing cluster whose CURRENT fused quad has the highest IoU with it if that IoU >= stage2.candidates.fuse_iou,
else it opens a new cluster.  Requiring IoU to the cluster's fused quad (not to any member) prevents chaining along
rows of neighbouring tiles.  Fused quad = conf-weighted mean of the members' corners after cyclically aligning each
member's corner order to the cluster (min squared corner distance).  A module predicted as panel by one model and as
crack/hotspot by another (or by the same model through multi-label NMS) is therefore ONE candidate carrying both
scores.  Clusters whose max conf < stage2.candidates.min_score are dropped.

Fold-comparable features (test vs OOF): the geometry (cluster membership, fused quad) uses every source, but every
source-dependent feature below is evaluated PER FOLD MODEL g over its own sources (n_src_total_g = 2 archs x TTA = 4,
reference quad = that model's own conf-weighted fused quad) and then averaged over the image's fold models:
  - "intensity" features (f_panel_*, f_anom_*, f_src_*, f_max_*, f_conf_max, f_panel_mean, f_anom_mean) over ALL fold
    models (a model without a member contributes 0),
  - ratio / shape features (f_anom_ratio, corner_std, f_mean_iou, f_arch_iou, f_vote_fold) over the fold models with
    a member,
  - image-level features (rel_area, f_overlap_max, f_cover_hi, f_conf_rank) per fold model over the candidates it has
    a member in (its own conf ranking), averaged over the fold models with a member; f_n_cand_img = mean over models.
OOF has one fold model per image, so every value equals the single-model definition; for test, E[feature] matches
the OOF distribution (a max over 20 sources would be stochastically larger than a max over 4, and Stage 5's
thresholds / logistic scorers are tuned on OOF).  n_src / n_src_total / f_vote stay pooled counts (f_vote = mean of the
per-model votes when every model has the same #sources).
Output columns (SCHEMAS.md) + extra features:
  key, split, mod, stem, cand_id (0.. by descending f_conf_max), poly (fused quad JSON), n_src, n_src_total, f_vote,
  f_panel_seg, f_panel_obb, f_anom_seg, f_anom_obb (sum over sources of that arch of the source's max conf for the
  class / #sources of that arch available), f_max_panel, f_max_anom, area, aspect, rel_area, mask_frac, corner_std,
  extra f_*:
    f_conf_max     max(f_max_panel, f_max_anom) of one fold model (test: mean over the fold models)
    f_panel_mean   sum over all sources of the source's max panel conf / n_src_total (= vote-weighted mean prob)
    f_anom_mean    same for the anomaly class
    f_anom_ratio   f_anom_mean / (f_anom_mean + f_panel_mean)
    f_src_seg      #seg sources present / #seg sources available   (f_src_obb likewise)
    f_n_raw        number of raw polygons in the cluster (incl. multi-label / duplicate rows)
    f_mean_iou     conf-weighted mean IoU of the per-source representative quads with the fused quad
    f_arch_iou     IoU between the seg-only and obb-only fused quads (NaN if one arch is absent)
    f_overlap_max  max IoU with any other candidate of the image
    f_cover_hi     fraction of the area covered by candidates with a higher f_conf_max (nested duplicates/fragments)
    f_conf_rank    percentile rank of f_conf_max inside the image (1 = best)
    f_n_cand_img   #candidates in the image with f_conf_max >= 0.25
    f_fold_frac    fraction of the image's fold models with a member in the cluster (OOF: 1.0)
    f_vote_fold    mean over those fold models of their vote n_src_g / n_src_total_g (OOF: = f_vote) - with
                   f_fold_frac the fold-comparable module-set eligibility of stage3_v2.base_set
  rel_area = area / median area of the image's candidates with f_conf_max >= 0.25 (all candidates if none).
  mask_frac = fraction of the rasterised quad that is non-black in the stage-1 mask.
  corner_std = RMS corner distance of the per-source representative (highest-conf) quads to the fused quad / sqrt(area).
  OOF only: gt_idx (best-IoU GT of any label, -1 if IoU < 0.1), gt_iou, gt_label, gt_cause (reasonbank cluster).
Per-mod parts are written to <oof|test_preds>/parts/candidates/{MOD}.parquet and merged into candidates.parquet.
Also diagnostics/stage2_gt_recall.parquet: one row per OOF GT object with its best candidate (recall analysis).

Report (diagnostics/stage2_report.json): per mod/arch/fold training summaries (results.csv + per-class val), per
mod/class/fold candidate recall @IoU .5/.75 and mean best IoU, #candidates/image vs #GT, anomaly-score AUROC on
matched candidates, a detector-only decision baseline (keep if score >= t, anomaly if anomaly score >= t_a; variants
'max' (f_conf_max / f_max_anom), 'mean' (f_panel_mean+f_anom_mean / f_anom_mean), 'ratio' (same keep score / f_anom_ratio
of kept candidates); coordinate-descent sweep) scored with fastscore, per-group comparison against
diagnostics/official_baseline_train_audit.json, anomaly false positives in G05..G12, cause-level match recall and
(both mods present) the combined 0.7*F1_TIoU + 0.3*F1_TEXT with the prior-MBR sentence per label.

Config keys: stage2.candidates.fuse_iou [0.5], stage2.candidates.min_score [0.02], stage5.workers [20] (pool size).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import stage2_data as D  # noqa: E402

STAGE = "STAGE_2"
NORMAL_GROUPS = D.NORMAL_GROUPS
REPORT = C.DIAG / "stage2_report.json"
GT_RECALL = C.DIAG / "stage2_gt_recall.parquet"
BASE_COLS = ["key", "split", "mod", "stem", "cand_id", "poly", "n_src", "n_src_total", "f_vote", "f_panel_seg",
             "f_panel_obb", "f_anom_seg", "f_anom_obb", "f_max_panel", "f_max_anom", "area", "aspect", "rel_area",
             "mask_frac", "corner_std"]
EXTRA_COLS = ["f_conf_max", "f_panel_mean", "f_anom_mean", "f_anom_ratio", "f_src_seg", "f_src_obb", "f_n_raw",
              "f_mean_iou", "f_arch_iou", "f_overlap_max", "f_cover_hi", "f_conf_rank", "f_n_cand_img",
              "f_fold_frac", "f_vote_fold"]
OOF_COLS = ["gt_idx", "gt_iou", "gt_label", "gt_cause"]


def cand_cfg() -> dict:
    c = dict((C.cfg().get("stage2", {}) or {}).get("candidates", {}) or {})
    c.setdefault("fuse_iou", 0.5)
    c.setdefault("min_score", 0.02)
    return c


def n_workers(default: int = 16) -> int:
    return int(min(default, (C.cfg().get("stage5", {}) or {}).get("workers", default), os.cpu_count() or 4))


# ============================================================================ geometry (vectorised shapely)
def _hulls(Q: np.ndarray):
    import shapely
    return shapely.convex_hull(shapely.polygons(np.asarray(Q, dtype=np.float64)))


def iou_1n(q: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """IoU of one quad against k quads (convex hulls, robust to bow-ties)."""
    import shapely
    a = _hulls(q[None])[0]
    B = _hulls(Q)
    inter = shapely.area(shapely.intersection(a, B))
    u = shapely.area(a) + shapely.area(B) - inter
    return np.where(u > 0, inter / np.maximum(u, 1e-12), 0.0)


def iou_pairs(A, B) -> np.ndarray:
    import shapely
    inter = shapely.area(shapely.intersection(A, B))
    u = shapely.area(A) + shapely.area(B) - inter
    return np.where(u > 0, inter / np.maximum(u, 1e-12), 0.0)


def align_to(q: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Cyclic shift of q's corners minimising the squared distance to ref's corners (both clockwise)."""
    d = [float(((np.roll(q, -s, axis=0) - ref) ** 2).sum()) for s in range(4)]
    return np.roll(q, -int(np.argmin(d)), axis=0)


def fuse(quads: np.ndarray, conf: np.ndarray, thr: float):
    """Greedy conf-ordered clustering. Returns (assign (N,), fused (K,4,2), aligned (N,4,2))."""
    N = len(quads)
    order = np.argsort(-conf, kind="stable")
    fq = np.zeros((N, 4, 2))
    fsum = np.zeros((N, 4, 2))
    fw = np.zeros(N)
    bb = np.zeros((N, 4))
    assign = np.full(N, -1, dtype=np.int64)
    aligned = np.zeros((N, 4, 2))
    K = 0
    for i in order:
        q = quads[i]
        x0, y0 = q.min(axis=0)
        x1, y1 = q.max(axis=0)
        k = -1
        if K:
            c = np.nonzero((bb[:K, 0] < x1) & (bb[:K, 2] > x0) & (bb[:K, 1] < y1) & (bb[:K, 3] > y0))[0]
            if len(c):
                ious = iou_1n(q, fq[c])
                j = int(np.argmax(ious))
                if ious[j] >= thr:
                    k = int(c[j])
        w = max(float(conf[i]), 1e-6)
        if k < 0:
            k = K
            K += 1
            qa = q
        else:
            qa = align_to(q, fq[k])
        aligned[i] = qa
        fsum[k] += w * qa
        fw[k] += w
        fq[k] = fsum[k] / fw[k]
        bb[k] = (fq[k][:, 0].min(), fq[k][:, 1].min(), fq[k][:, 0].max(), fq[k][:, 1].max())
        assign[i] = k
    return assign, fq[:K].copy(), aligned


# ============================================================================ per-image processing
def _mask_frac(mask: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """Share of each rasterised quad's pixels that are non-black; quad pixels outside the image count as black."""
    import cv2
    H, W = mask.shape
    out = np.zeros(len(quads))
    for i, q in enumerate(quads):
        x0, y0 = int(math.floor(q[:, 0].min())), int(math.floor(q[:, 1].min()))
        x1, y1 = int(math.ceil(q[:, 0].max())) + 1, int(math.ceil(q[:, 1].max())) + 1
        r = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(r, [np.round((q - [x0, y0]) * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
        n = int(r.sum())
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if n == 0 or cx1 <= cx0 or cy1 <= cy0:
            continue
        rr = r[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0] > 0
        out[i] = float(mask[cy0:cy1, cx0:cx1][rr].sum()) / n
    return out


def _fold_feats(mg: np.ndarray, fq_all: np.ndarray, quads, aligned, conf, cls, src, src_arch, n_av: dict,
                n_tot: int) -> dict:
    """Cluster features computed from the members `mg` of ONE fold model (its n_tot sources: 2 archs x TTA) exactly as
    an OOF cluster of that model is described.  Reference quad for the disagreement features: fq_all when the fold's
    members are the whole cluster (OOF: bit-identical to a single-model fusion), else the conf-weighted mean of the
    fold's aligned members (the quad that model alone would have produced)."""
    best, rep = {}, {}
    for i in mg:
        s, c = int(src[i]), int(cls[i])
        if conf[i] > best.get((s, c), -1.0):
            best[(s, c)] = float(conf[i])
        if s not in rep or conf[i] > conf[rep[s]]:
            rep[s] = i
    present = sorted(rep)
    f = {"n_src": len(present), "n_raw": int(len(mg))}
    for arch in ("seg", "obb"):
        nav = n_av[arch]
        for c, nm in ((0, "panel"), (1, "anom")):
            tot = sum(v for (s, cl), v in best.items() if cl == c and src_arch[s] == arch)
            f[f"f_{nm}_{arch}"] = tot / nav if nav else 0.0
        f[f"f_src_{arch}"] = (sum(src_arch[s] == arch for s in present) / nav) if nav else 0.0
    pm = [conf[i] for i in mg if cls[i] == 0]
    am = [conf[i] for i in mg if cls[i] == 1]
    f["f_max_panel"] = float(max(pm)) if pm else 0.0
    f["f_max_anom"] = float(max(am)) if am else 0.0
    f["f_conf_max"] = float(conf[mg].max())
    f["f_panel_mean"] = sum(v for (s, cl), v in best.items() if cl == 0) / max(n_tot, 1)
    f["f_anom_mean"] = sum(v for (s, cl), v in best.items() if cl == 1) / max(n_tot, 1)
    f["f_anom_ratio"] = f["f_anom_mean"] / max(f["f_anom_mean"] + f["f_panel_mean"], 1e-6)
    f["vote"] = len(present) / max(n_tot, 1)
    if fq_all is not None:
        ref = fq_all
    else:
        w = np.maximum(conf[mg], 1e-6)[:, None, None]
        ref = C.order_quad((aligned[mg] * w).sum(0) / w.sum())
    reps = np.stack([align_to(quads[rep[s]], ref) for s in present])
    rw = np.array([conf[rep[s]] for s in present])
    d2 = ((reps - ref[None]) ** 2).sum(axis=2).mean(axis=1)
    f["corner_std"] = float(math.sqrt(d2.mean()) / max(math.sqrt(C.poly_area(ref)), 1e-6))
    ious = iou_1n(ref, reps)
    f["f_mean_iou"] = float((ious * rw).sum() / max(rw.sum(), 1e-9))
    arch_q = {}
    for arch in ("seg", "obb"):
        im = [i for i in mg if src_arch[src[i]] == arch]
        if im:
            w = conf[im][:, None, None]
            arch_q[arch] = (np.stack([align_to(quads[i], ref) for i in im]) * w).sum(0) / w.sum()
    f["f_arch_iou"] = float(iou_1n(arch_q["seg"], arch_q["obb"][None])[0]) if len(arch_q) == 2 else float("nan")
    return f


# features averaged over ALL fold models (a fold model without a member contributes 0 = "it did not see it") ...
_MEAN_ALL = ("f_panel_seg", "f_panel_obb", "f_anom_seg", "f_anom_obb", "f_src_seg", "f_src_obb", "f_max_panel",
             "f_max_anom", "f_conf_max", "f_panel_mean", "f_anom_mean")
# ... and over the fold models that have a member (ratio / shape features, undefined without one)
_MEAN_PRESENT = ("f_anom_ratio", "corner_std", "f_mean_iou", "f_arch_iou", "vote")


def process_image(job: dict):
    """-> (candidate rows, gt recall rows) for one image. job keys: key, split, mod, src (N,), cls (N,) 0/1,
    conf (N,), quads (N,4,2), sources [(fold, arch, tta)] available, gt (OOF only, list of objs with cause).

    Geometry is fused jointly over every source (OOF: the image's fold model = 4 sources; test: all fold models = 20).
    Every source-dependent feature is computed PER FOLD MODEL (over that model's own sources, with the formulas of a
    single-model fusion) and then averaged over the fold models, so a test candidate's features have the scale of an
    OOF candidate's (a max over 20 sources is stochastically larger than a max over 4; Stage 5's thresholds / logistic
    scorers are tuned on OOF).  With one fold model (OOF) this reduces exactly to the single-model features."""
    import cv2
    import shapely
    cv2.setNumThreads(1)
    cc = cand_cfg()
    key, split, mod = job["key"], job["split"], job["mod"]
    _, _, stem = C.parse_key(key)
    sources = job["sources"]
    n_tot = len(sources)
    src_arch = np.array([a for _, a, _ in sources])
    src_fold = np.array([int(f) for f, _, _ in sources])
    fold_ids = sorted(set(src_fold.tolist()))
    G = max(len(fold_ids), 1)
    fsrc = {g: np.flatnonzero(src_fold == g) for g in fold_ids}
    n_av = {g: {"seg": int((src_arch[fsrc[g]] == "seg").sum()), "obb": int((src_arch[fsrc[g]] == "obb").sum())}
            for g in fold_ids}
    quads, conf, cls, src = job["quads"], job["conf"], job["cls"], job["src"]
    rows = []
    if len(quads):
        assign, fused, aligned = fuse(quads, conf, float(cc["fuse_iou"]))
        mem_fold = src_fold[src]
        K = len(fused)
        cands = []
        for k in range(K):
            mem = np.nonzero(assign == k)[0]
            cmax = float(conf[mem].max())
            if cmax < float(cc["min_score"]):
                continue
            fq = C.order_quad(fused[k])
            area = C.poly_area(fq)
            ar, asp, _ = D.quad_stats(fq)
            pres = np.zeros(G, bool)
            conf_g = np.zeros(G)
            per = []
            for gi, g in enumerate(fold_ids):
                mg = mem[mem_fold[mem] == g]
                if not len(mg):
                    continue
                pf = _fold_feats(mg, fq if len(mg) == len(mem) else None, quads, aligned, conf, cls, src, src_arch,
                                 n_av[g], len(fsrc[g]))
                pres[gi], conf_g[gi] = True, pf["f_conf_max"]
                per.append(pf)
            f = {c: float(sum(pf[c] for pf in per) / G) for c in _MEAN_ALL}
            for c in _MEAN_PRESENT:
                v = np.array([pf[c] for pf in per], dtype=np.float64)
                f[c] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
            n_src = int(sum(pf["n_src"] for pf in per))
            cands.append({"fq": fq, "n_src": n_src, "f_n_raw": int(round(sum(pf["n_raw"] for pf in per) / G)),
                          "area": area, "aspect": asp, "pres": pres, "conf_g": conf_g,
                          "f_fold_frac": float(pres.sum() / G), "f_vote_fold": f.pop("vote"), **f})
        if cands:
            cands.sort(key=lambda r: -r["f_conf_max"])
            n = len(cands)
            Q = np.stack([r["fq"] for r in cands])
            Gm = _hulls(Q)
            areas = np.array([r["area"] for r in cands])
            PRES = np.stack([r["pres"] for r in cands])            # (n, G) fold model has a member
            CONF = np.stack([r["conf_g"] for r in cands])          # (n, G) that model's f_conf_max (0 if absent)
            # pairwise overlaps between candidates (geometry shared by all fold models)
            tree = shapely.STRtree(Gm)
            ii, jj = tree.query(Gm, predicate="intersects")
            sel = ii != jj
            ii, jj = ii[sel], jj[sel]
            piou = iou_pairs(Gm[ii], Gm[jj]) if len(ii) else np.zeros(0)
            # image-level features per fold model over the candidates it has a member in, then averaged over the
            # fold models present in each candidate (OOF: one model -> the single-model definition)
            acc = {c: np.zeros(n) for c in ("rel_area", "f_overlap_max", "f_cover_hi", "f_conf_rank")}
            n_hi_g = []
            for gi in range(G):
                pg = PRES[:, gi]
                if not pg.any():
                    n_hi_g.append(0)
                    continue
                cg = CONF[:, gi]
                hi = pg & (cg >= 0.25)
                n_hi_g.append(int(hi.sum()))
                med = float(np.median(areas[hi])) if hi.any() else float(np.median(areas[pg]))
                acc["rel_area"][pg] += areas[pg] / max(med, 1e-9)
                # this model's ranking: its own conf desc, ties by the global (fold-averaged) order
                idx = np.flatnonzero(pg)
                idx = idx[np.argsort(-cg[idx], kind="stable")]
                pos = np.full(n, -1)
                pos[idx] = np.arange(len(idx))
                acc["f_conf_rank"][idx] += 1.0 - np.arange(len(idx)) / len(idx)
                both = pg[ii] & pg[jj]
                if both.any():
                    ov = np.zeros(n)
                    np.maximum.at(ov, ii[both], piou[both])
                    acc["f_overlap_max"] += ov
                    higher = both & (pos[jj] < pos[ii])
                    for a in np.unique(ii[higher]):
                        others = Gm[jj[higher & (ii == a)]]
                        inter = shapely.union_all(shapely.intersection(Gm[a], others))
                        acc["f_cover_hi"][a] += float(shapely.area(inter) / max(shapely.area(Gm[a]), 1e-9))
            npres = np.maximum(PRES.sum(axis=1), 1)
            img = {c: v / npres for c, v in acc.items()}
            n_hi = int(round(sum(n_hi_g) / G))
            mask = C.load_mask(split, mod, stem)
            mfrac = _mask_frac(mask, Q)
            for cid, r in enumerate(cands):
                rows.append({"key": key, "split": split, "mod": mod, "stem": stem, "cand_id": cid,
                             "poly": C.poly_to_json(r["fq"]), "n_src": int(r["n_src"]), "n_src_total": n_tot,
                             "f_vote": r["n_src"] / max(n_tot, 1),
                             "f_panel_seg": r["f_panel_seg"], "f_panel_obb": r["f_panel_obb"],
                             "f_anom_seg": r["f_anom_seg"], "f_anom_obb": r["f_anom_obb"],
                             "f_max_panel": r["f_max_panel"], "f_max_anom": r["f_max_anom"],
                             "area": r["area"], "aspect": r["aspect"], "rel_area": float(img["rel_area"][cid]),
                             "mask_frac": float(mfrac[cid]), "corner_std": r["corner_std"],
                             "f_conf_max": r["f_conf_max"], "f_panel_mean": r["f_panel_mean"],
                             "f_anom_mean": r["f_anom_mean"], "f_anom_ratio": r["f_anom_ratio"],
                             "f_src_seg": r["f_src_seg"], "f_src_obb": r["f_src_obb"], "f_n_raw": r["f_n_raw"],
                             "f_mean_iou": r["f_mean_iou"], "f_arch_iou": r["f_arch_iou"],
                             "f_overlap_max": float(img["f_overlap_max"][cid]),
                             "f_cover_hi": float(img["f_cover_hi"][cid]),
                             "f_conf_rank": float(img["f_conf_rank"][cid]), "f_n_cand_img": n_hi,
                             "f_fold_frac": r["f_fold_frac"], "f_vote_fold": r["f_vote_fold"]})
    gt_rows = []
    if job.get("gt") is not None:
        gt = job["gt"]
        Gg = np.array([C.to_shapely(o["points"]) for o in gt], dtype=object)
        best_c = np.full(len(rows), -1)
        best_ci = np.zeros(len(rows))
        best_g = np.full(len(gt), -1)
        best_gi = np.zeros(len(gt))
        n50 = np.zeros(len(gt), dtype=np.int64)
        if rows and len(gt):
            Gc = _hulls(np.stack([C.poly_from_json(r["poly"]) for r in rows]))
            ci, gi = shapely.STRtree(Gg).query(Gc, predicate="intersects")
            if len(ci):
                v = iou_pairs(Gc[ci], Gg[gi])
                for a, b, x in zip(ci, gi, v):
                    if x > best_ci[a]:
                        best_ci[a], best_c[a] = x, b
                    if x > best_gi[b]:
                        best_gi[b], best_g[b] = x, a
                    if x >= 0.5:
                        n50[b] += 1
        for r, b, x in zip(rows, best_c, best_ci):
            ok = b >= 0 and x >= 0.1
            r["gt_idx"] = int(b) if ok else -1
            r["gt_iou"] = float(x)
            r["gt_label"] = gt[b]["label"] if ok else None
            r["gt_cause"] = gt[b].get("cause") if ok else None
        fo = C.fold_of()
        grp = C.groups()
        for g, o in enumerate(gt):
            a = int(best_g[g])
            gt_rows.append({"key": key, "mod": mod, "stem": stem, "fold": int(fo[stem]), "group": grp.get(stem),
                            "gt_idx": g, "label": o["label"], "cause": o.get("cause"),
                            "best_iou": float(best_gi[g]), "best_cand_id": a,
                            "best_cand_conf_max": float(rows[a]["f_conf_max"]) if a >= 0 else 0.0,
                            "best_cand_anom": float(rows[a]["f_max_anom"]) if a >= 0 else 0.0,
                            "n_cand_iou50": int(n50[g])})
    return rows, gt_rows


# ============================================================================ fuse driver
def available_sources(which: str, mod: str) -> dict:
    """{fold: [(fold, arch, tta), ...]} of the model parts present for this mod/split."""
    import stage2_detect as S
    out = {}
    for p in sorted(S.parts_dir(which).glob(f"{mod}_*_f*.parquet")):
        _, arch, f = p.stem.split("_")
        f = int(f[1:])
        for t in S.ttas():
            out.setdefault(f, []).append((f, arch, t))
    return out


def oof_keys(mod: str, folds) -> list:
    return [C.key_of("train", mod, s) for f in sorted(folds) for s in D.fold_lists(f)[1]]


def build_jobs(which: str, mod: str):
    import pyarrow.parquet as pq
    import reasonbank as RB
    import stage2_detect as S
    av = available_sources(which, mod)
    if not av:
        return [], {}
    path = S.merged_path(which)
    t = pq.read_table(path, columns=["key", "mod", "fold", "arch", "tta", "label", "conf", "poly"],
                      filters=[("mod", "==", mod)])
    df = t.to_pandas()
    if which == "oof":
        keys = oof_keys(mod, av.keys())
        gt = RB.gt_with_causes(C.load_gt(mod))
    else:
        keys = [C.key_of("test", mod, s) for s in D.test_stems()]
        gt = None
    split = "train" if which == "oof" else "test"
    anom = C.ANOM[mod]
    jobs = []
    groups = dict(tuple(df.groupby("key", sort=False))) if len(df) else {}
    all_sources = sorted({s for v in av.values() for s in v})
    for key in keys:
        _, _, stem = C.parse_key(key)
        if which == "oof":
            srcs = av[C.fold_of()[stem]]
        else:
            srcs = all_sources
        sidx = {s: i for i, s in enumerate(srcs)}
        g = groups.get(key)
        if g is not None and len(g):
            sk = list(zip(g["fold"].astype(int), g["arch"], g["tta"]))
            keep = np.array([s in sidx for s in sk])
            g = g[keep]
            sk = [s for s, k in zip(sk, keep) if k]
            quads = np.stack([np.asarray(json.loads(p), dtype=np.float64) for p in g["poly"]]) if len(g) else \
                np.zeros((0, 4, 2))
            src = np.array([sidx[s] for s in sk], dtype=np.int64)
            cls = (g["label"].values == anom).astype(np.int64)
            conf = g["conf"].values.astype(np.float64)
        else:
            quads, src, cls, conf = np.zeros((0, 4, 2)), np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
        jobs.append({"key": key, "split": split, "mod": mod, "sources": srcs, "quads": quads, "src": src,
                     "cls": cls, "conf": conf, "gt": gt[key] if gt is not None else None})
    return jobs, av


def fuse_mod(which: str, mod: str, workers: int):
    import pandas as pd
    with C.timed(f"stage2/candidates/{which} {mod}"):
        jobs, av = build_jobs(which, mod)
        if not jobs:
            print(f"[stage2_candidates] no {which} raw parts for {mod} -> skip")
            return None
        print(f"[stage2_candidates] {which} {mod}: {len(jobs)} images, "
              f"{sum(len(j['conf']) for j in jobs)} raw polys, sources/fold={ {k: len(v) for k, v in av.items()} }")
        rows, gtr = [], []
        jobs.sort(key=lambda j: -len(j["conf"]))      # big images first for load balance
        with D.spawn_pool(workers) as ex:
            for r, g in ex.map(process_image, jobs, chunksize=1):
                rows += r
                gtr += g
        cols = BASE_COLS + EXTRA_COLS + (OOF_COLS if which == "oof" else [])
        df = pd.DataFrame(rows, columns=cols)
        df = df.sort_values(["key", "cand_id"], kind="stable").reset_index(drop=True)
        for c in ("cand_id", "n_src", "n_src_total", "f_n_raw", "f_n_cand_img") + (("gt_idx",) if which == "oof" else ()):
            df[c] = df[c].astype("int64")
        base = C.OOF if which == "oof" else C.TEST_PREDS
        part = base / "parts" / "candidates" / f"{mod}.parquet"
        _save_atomic(df, part)
        if which == "oof":
            _save_atomic(pd.DataFrame(gtr), C.DIAG / "parts" / f"stage2_gt_recall_{mod}.parquet")
        _merge(base / "parts" / "candidates", base / "candidates.parquet")
        if which == "oof":
            _merge(C.DIAG / "parts", GT_RECALL, pattern="stage2_gt_recall_*.parquet")
    print(f"[stage2_candidates] {which} {mod}: {len(df)} candidates "
          f"({len(df) / max(len(jobs), 1):.1f}/img)")
    return df


def _save_atomic(df, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _merge(pdir: Path, out: Path, pattern: str = "*.parquet"):
    import pandas as pd
    with D.file_lock(pdir / ".merge.lock"):
        files = sorted(pdir.glob(pattern))
        if not files:
            return
        dfs = [pd.read_parquet(f) for f in files]
        dfs = [d for d in dfs if len(d)] or dfs[:1]
        df = pd.concat(dfs, ignore_index=True)
        _save_atomic(df, out)


# ============================================================================ report
def _auc(y, s):
    try:
        from sklearn.metrics import roc_auc_score
        y = np.asarray(y)
        return round(float(roc_auc_score(y, s)), 4) if 0 < y.sum() < len(y) else None
    except Exception:
        return None


def _model_summaries() -> dict:
    import stage2_detect as S
    out = {}
    for mod in C.MODS:
        for arch in ("seg", "obb"):
            for f in range(C.N_FOLDS):
                cd = S.ckpt_dir(mod, arch, f)
                if (cd / "train_info.json").exists():
                    ti = C.read_json(cd / "train_info.json")
                    out[f"{mod}_{arch}_f{f}"] = {k: ti.get(k) for k in ("results", "val_per_class_best", "wall_sec",
                                                                       "epochs", "imgsz", "batch",
                                                                       "peak_vram_alloc_gb", "peak_vram_reserved_gb")}
                elif (cd / "results.csv").exists():
                    out[f"{mod}_{arch}_f{f}"] = {"results": S.results_summary(cd / "results.csv")}
    return out


def _stats_job(args):
    import fastscore as FS
    k, p, g = args
    return k, FS.image_stats(p, g)


class Scorer:
    """fastscore.image_stats over many images in a persistent spawn pool (fastscore's own pool forks)."""

    def __init__(self, workers: int):
        self.workers = workers
        self.ex = D.spawn_pool(workers) if workers > 1 else None

    def stats(self, pred: dict, gt: dict, keys) -> dict:
        jobs = [(k, pred.get(k, []), gt.get(k, [])) for k in keys]
        if self.ex is None or len(jobs) < 16:
            return dict(map(_stats_job, jobs))
        return dict(self.ex.map(_stats_job, jobs, chunksize=max(1, len(jobs) // (4 * self.workers))))

    def close(self):
        if self.ex is not None:
            self.ex.shutdown()


def _decide(cands_by_key: dict, keys, t: float, ta: float, variant: str, mod: str, reason: str | None = None):
    """Detector-only decision -> {key: [pred objs]}."""
    anom = C.ANOM[mod]
    pred = {}
    for k in keys:
        out = []
        c = cands_by_key.get(k)
        if c is not None:
            s, a, polys = c[variant]
            if variant == "ratio":                      # anomaly share only counts for kept candidates
                a = np.where(s >= t, a, 0.0)
            for i in np.nonzero((a >= ta) | (s >= t))[0]:
                lab = anom if a[i] >= ta else "solar_panel"
                o = {"label": lab, "points": polys[i]}
                if lab != "solar_panel" and reason:
                    o["reason"] = reason
                out.append(o)
        pred[k] = out
    return pred


def decision_sweep(cdf, mod: str, keys: list, gt: dict, scorer: Scorer) -> dict:
    import fastscore as FS
    cands_by_key = _by_key(cdf)
    T = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8]
    TA = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    out = {}
    for variant in ("max", "mean", "ratio"):
        cache = {}

        def ev(t, ta, cache=cache, variant=variant):
            if (t, ta) not in cache:
                st = scorer.stats(_decide(cands_by_key, keys, t, ta, variant, mod), gt, keys)
                agg = FS.aggregate(st)
                cache[(t, ta)] = (agg, st)
            return cache[(t, ta)][0]["F1_TIoU"]
        t, ta = 0.25, 0.3
        for _ in range(2):                                      # coordinate descent
            t = max(T, key=lambda x: (ev(x, ta), -abs(x - 0.25)))
            ta = max(TA, key=lambda x: (ev(t, x), -abs(x - 0.3)))
        agg, st = cache[(t, ta)]
        out[variant] = {"best": {"t": t, "t_a": ta, "F1_TIoU": round(agg["F1_TIoU"], 4),
                                 "per_class": _round(agg["per_class"])},
                        "sweep": [{"t": a, "t_a": b, "F1_TIoU": round(v[0]["F1_TIoU"], 4),
                                   **{c: round(v[0]["per_class"][c]["F1_c"], 4) for c in ("solar_panel", C.ANOM[mod])}}
                                  for (a, b), v in sorted(cache.items())],
                        "_stats": st}
    return out


def _round(d):
    if isinstance(d, dict):
        return {k: _round(v) for k, v in d.items()}
    if isinstance(d, float):
        return round(d, 4)
    return d


def report(workers: int):
    import pandas as pd
    import fastscore as FS
    import reasonbank as RB
    cpath = C.OOF / "candidates.parquet"
    rep = {"meta": {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": C.SMOKE, "plan": str(C.PLAN),
                    "fuse_iou": cand_cfg()["fuse_iou"], "min_score": cand_cfg()["min_score"],
                    "note": "OOF of the fold models; folds are scene-aware but rare causes (crack_2, hotspot_2) are "
                            "single physical arrays seen in several folds -> optimistic for them. Official baseline "
                            "audit is IN-SAMPLE (trained on these images) -> optimistic too."},
           "models": _model_summaries()}
    if not cpath.exists():
        rep["error"] = "no oof/candidates.parquet"
        C.write_json(REPORT, rep)
        return rep
    cdf = pd.read_parquet(cpath)
    gtr = pd.read_parquet(GT_RECALL) if GT_RECALL.exists() else pd.DataFrame()
    base = _load_baseline()
    gt_all = RB.gt_with_causes(C.load_gt())
    scorer = Scorer(workers)
    grp = C.groups()
    best_params, stats_by_mod, keys_by_mod = {}, {}, {}
    for mod in C.MODS:
        av = available_sources("oof", mod)
        if not av:
            continue
        anom = C.ANOM[mod]
        keys = oof_keys(mod, av.keys())
        keys_by_mod[mod] = keys
        m = cdf[cdf["mod"] == mod]
        g = gtr[gtr["mod"] == mod] if len(gtr) else gtr
        R = {"folds": sorted(av), "n_images": len(keys), "n_candidates": int(len(m))}
        # ---- recall per class / fold
        rec = {}
        for f in sorted(av) + ["all"]:
            gf = g if f == "all" else g[g["fold"] == f]
            for lab in ("solar_panel", anom):
                x = gf[gf["label"] == lab]
                if not len(x):
                    continue
                rec.setdefault(str(f), {})[lab] = {
                    "n_gt": int(len(x)), "recall_iou50": round(float((x["best_iou"] >= 0.5).mean()), 4),
                    "recall_iou75": round(float((x["best_iou"] >= 0.75).mean()), 4),
                    "mean_best_iou": round(float(x["best_iou"].mean()), 4),
                    "dup_rate_iou50": round(float((x["n_cand_iou50"] > 1).mean()), 4)}
                if lab == anom:
                    y = x[x["best_iou"] >= 0.5]
                    rec[str(f)][lab]["share_matched_with_anom_conf>=0.1"] = \
                        round(float((y["best_cand_anom"] >= 0.1).sum() / len(x)), 4)
                    rec[str(f)][lab]["share_matched_with_anom_conf>=0.25"] = \
                        round(float((y["best_cand_anom"] >= 0.25).sum() / len(x)), 4)
        R["candidate_recall"] = rec
        if len(g):
            ca = g[g["label"] == anom].groupby("cause")
            R["anomaly_recall_iou50_by_cause"] = {c: {"n": int(len(x)), "geom": round(float((x["best_iou"] >= .5).mean()), 4),
                                                      "with_anom_conf>=0.25": round(float(((x["best_iou"] >= .5) & (x["best_cand_anom"] >= .25)).mean()), 4)}
                                                  for c, x in ca}
        # ---- counts per image
        n_gt = {k: len(gt_all[k]) for k in keys}
        per_img = m.groupby("key").agg(n=("cand_id", "size"), n25=("f_conf_max", lambda v: int((v >= .25).sum())),
                                       n50=("f_conf_max", lambda v: int((v >= .5).sum())))
        per_img = per_img.reindex(keys).fillna(0)
        gts = np.array([n_gt[k] for k in keys], dtype=float)
        R["counts"] = {"gt_per_img": round(float(gts.mean()), 2), "cand_per_img": round(float(per_img["n"].mean()), 2),
                       "cand_conf25_per_img": round(float(per_img["n25"].mean()), 2),
                       "cand_conf50_per_img": round(float(per_img["n50"].mean()), 2),
                       "median_ratio_conf25_to_gt": round(float(np.median(per_img["n25"].values / np.maximum(gts, 1))), 3)}
        # ---- anomaly score separability on geometry-matched candidates
        mm = m[m["gt_iou"] >= 0.5]
        y = (mm["gt_label"] == anom).astype(int).values
        R["anomaly_auroc_on_matched"] = {"n": int(len(mm)), "n_anom": int(y.sum()),
                                         "f_max_anom": _auc(y, mm["f_max_anom"].values),
                                         "f_anom_mean": _auc(y, mm["f_anom_mean"].values),
                                         "f_anom_ratio": _auc(y, mm["f_anom_ratio"].values)}
        # ---- detector-only decision baseline
        gt_mod = {k: gt_all[k] for k in keys}
        with C.timed(f"stage2/report/sweep {mod}"):
            sw = decision_sweep(m, mod, keys, gt_mod, scorer)
        bv = max(sw, key=lambda v: sw[v]["best"]["F1_TIoU"])
        st = sw[bv].pop("_stats")
        for v in sw:
            sw[v].pop("_stats", None)
        R["decision_baseline"] = {"best_variant": bv, **sw}
        best_params[mod] = (bv, sw[bv]["best"]["t"], sw[bv]["best"]["t_a"])
        stats_by_mod[mod] = st
        # ---- per group vs official baseline
        bg = {}
        for G in sorted({grp[C.parse_key(k)[2]] for k in keys}):
            gk = [k for k in keys if grp[C.parse_key(k)[2]] == G]
            agg = FS.aggregate(st, gk)
            ours = {"n_images": len(gk), "F1_TIoU": round(agg["F1_TIoU"], 4),
                    **{c: round(agg["per_class"][c]["F1_c"], 4) for c in agg["classes_used"]}}
            b = ((base or {}).get("by_group", {}).get(G, {}) or {}).get(mod)
            bb = {"F1_TIoU": b["F1_TIoU"], **{c: b["per_class"][c]["F1_c"] for c in b.get("classes_used", [])}} if b else None
            bg[G] = {"ours_oof": ours, "official_in_sample": bb}
        R["by_group_vs_baseline"] = bg
        ov = FS.aggregate(st)
        bm = ((base or {}).get("by_modality", {}) or {}).get(mod)
        R["overall_vs_baseline"] = {"ours_oof": {"F1_TIoU": round(ov["F1_TIoU"], 4),
                                                 **{c: round(ov["per_class"][c]["F1_c"], 4) for c in ov["classes_used"]}},
                                    "official_in_sample": ({"F1_TIoU": bm["F1_TIoU"],
                                                            **{c: bm["per_class"][c]["F1_c"] for c in bm["classes_used"]}}
                                                           if bm else None)}
        # ---- anomaly false positives in pure-normal groups + cause recall at the chosen thresholds
        pred = _decide(_by_key(m), keys, sw[bv]["best"]["t"], sw[bv]["best"]["t_a"], bv, mod)
        fp, fp_by_g, cause_m, cause_t = 0, {}, {}, {}
        for k in keys:
            G = grp[C.parse_key(k)[2]]
            pairs = FS.match_anomalies(pred[k], gt_all[k])
            matched_p = {pi for _, pi, _ in pairs}
            matched_g = {gi for gi, _, _ in pairs}
            if G in NORMAL_GROUPS:
                n = sum(1 for i, o in enumerate(pred[k]) if o["label"] == anom and i not in matched_p)
                fp += n
                if n:
                    fp_by_g[G] = fp_by_g.get(G, 0) + n
            for gi, o in enumerate(gt_all[k]):
                if o["label"] == anom:
                    c = o.get("cause")
                    cause_t[c] = cause_t.get(c, 0) + 1
                    cause_m[c] = cause_m.get(c, 0) + (gi in matched_g)
        bam = (base or {}).get("anomaly_matching", {})
        R["anomaly_fp_G05_G12"] = {"ours_oof": fp, "by_group": fp_by_g,
                                   "official_in_sample_total_both_mods": ((base or {}).get("anomaly_pred_analysis", {})
                                                                          .get("G05_G12", {}).get("n_false_positive"))}
        R["cause_match_recall_iou50"] = {c: {"ours_oof": round(cause_m[c] / cause_t[c], 4), "n": cause_t[c],
                                             "official_in_sample": (bam.get(f"cause:{c}") or {}).get("recall_iou50")}
                                         for c in sorted(cause_t)}
        rep[mod] = R
    # ---- combined score with prior-MBR sentences (needs both modalities)
    if len(best_params) == 2:
        sent = {lab: RB.mbr_select(RB.prior(lab), lab)[0] for lab in ("crack", "hotspot")}
        pred, keys = {}, []
        for mod, (v, t, ta) in best_params.items():
            m = cdf[cdf["mod"] == mod]
            pred.update(_decide(_by_key(m), keys_by_mod[mod], t, ta, v, mod, reason=sent[C.ANOM[mod]]))
            keys += keys_by_mod[mod]
        st = {}
        for mod in best_params:
            st.update(stats_by_mod[mod])
        loc = FS.aggregate(st, keys)
        txt = FS.f1_text(pred, {k: gt_all[k] for k in keys}, RB.make_sent_score(), keys)
        rep["combined_detector_only"] = {
            "params": {m: {"variant": v, "t": t, "t_a": ta} for m, (v, t, ta) in best_params.items()},
            "prior_sentences": sent, "F1_TIoU": round(loc["F1_TIoU"], 4), "per_class": _round(loc["per_class"]),
            "F1_TEXT": round(txt["F1_TEXT"], 4), "text_raw": round(txt.get("raw", 0.0), 4),
            "text_why": txt.get("why"), "text_per_cause": txt.get("per_cause"),
            "score": round(0.7 * loc["F1_TIoU"] + 0.3 * txt["F1_TEXT"], 4),
            "official_in_sample": {k: (base or {}).get("overall", {}).get(k) for k in ("F1_TIoU",)}}
    scorer.close()
    C.write_json(REPORT, rep)
    print(f"[stage2_candidates] report -> {REPORT}")
    return rep


def _by_key(m):
    out = {}
    for k, g in m.groupby("key", sort=False):
        polys = [C.poly_from_json(p).tolist() for p in g["poly"]]
        tot = (g["f_panel_mean"] + g["f_anom_mean"]).values
        out[k] = {"max": (g["f_conf_max"].values, g["f_max_anom"].values, polys),
                  "mean": (tot, g["f_anom_mean"].values, polys),
                  "ratio": (tot, g["f_anom_ratio"].values, polys)}
    return out


def _load_baseline():
    p = C.PLAN_MAIN / "diagnostics" / "official_baseline_train_audit.json"
    return C.read_json(p) if p.exists() else None


# ============================================================================ selftest
def selftest(n_img: int = 12, workers: int = 8) -> bool:
    """Synthetic raw polygons from GT (4 sources, jitter, duplicates, multi-label rows, FPs) -> fusion must give
    ~1 candidate per GT with high IoU and must not merge neighbouring tiles."""
    import reasonbank as RB
    rng = np.random.default_rng(0)
    G = C.groups()
    ok = True
    for mod in C.MODS:
        gt = RB.gt_with_causes(C.load_gt(mod))
        # dense-tile images (G02) + module images
        stems = [s for s in C.stems("train") if G[s] == "G02"][: n_img // 2] + \
                [s for s in C.stems("train") if G[s] == "G04"][: n_img // 2]
        sources = [(0, a, t) for a in ("seg", "obb") for t in ("none", "hflip")]
        jobs = []
        for s in stems:
            key = C.key_of("train", mod, s)
            Q, S, L, P = [], [], [], []
            for o in gt[key]:
                q = D._obj_quads([o])[0]
                sz = math.sqrt(max(C.poly_area(q), 1.0))
                is_anom = o["label"] != "solar_panel"
                for si in range(4):
                    if rng.random() < 0.1:
                        continue                                    # a source misses it
                    jq = C.order_quad(q + rng.normal(0, 0.015 * sz, q.shape))
                    c = rng.uniform(0.5, 0.95)
                    Q.append(jq); S.append(si); L.append(int(is_anom)); P.append(c)
                    Q.append(jq); S.append(si); L.append(1 - int(is_anom)); P.append(c * rng.uniform(0.05, 0.4))
                    if rng.random() < 0.3:                          # low-conf duplicate
                        Q.append(C.order_quad(q + rng.normal(0, 0.04 * sz, q.shape))); S.append(si)
                        L.append(int(is_anom)); P.append(c * 0.2)
            jobs.append({"key": key, "split": "train", "mod": mod, "sources": sources,
                         "quads": np.array(Q).reshape(-1, 4, 2), "src": np.array(S, dtype=np.int64),
                         "cls": np.array(L, dtype=np.int64), "conf": np.array(P), "gt": gt[key]})
        with D.spawn_pool(workers) as ex:
            res = list(ex.map(process_image, jobs))
        n_gt = sum(len(j["gt"]) for j in jobs)
        n_c = sum(len(r) for r, _ in res)
        best = np.array([g["best_iou"] for _, gr in res for g in gr])
        dup = np.array([g["n_cand_iou50"] for _, gr in res for g in gr])
        anom_ok = np.mean([g["best_cand_anom"] >= 0.5 for _, gr in res for g in gr if g["label"] != "solar_panel"]
                          or [1.0])
        vote = np.mean([r["f_vote"] for rr, _ in res for r in rr if r["gt_iou"] >= 0.5])
        good = (best >= 0.75).mean() > 0.97 and (dup > 1).mean() < 0.03 and n_c <= 1.15 * n_gt and anom_ok > 0.95
        ok &= bool(good)
        print(f"[selftest] {mod}: imgs={len(jobs)} gt={n_gt} cands={n_c} recall@.75={(best >= .75).mean():.3f} "
              f"meanIoU={best.mean():.3f} dup={(dup > 1).mean():.3f} anom_scored={anom_ok:.3f} vote={vote:.2f} "
              f"-> {'PASS' if good else 'FAIL'}")
    return ok


# ============================================================================ CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mods", default="EO,IR")
    ap.add_argument("--which", default="oof,test")
    ap.add_argument("--steps", default="fuse,report")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    workers = args.workers or n_workers()
    if args.selftest:
        sys.exit(0 if selftest(workers=workers) else 1)
    mods = D._parse_list(args.mods, C.MODS)
    which = D._parse_list(args.which, ("oof", "test"))
    steps = D._parse_list(args.steps, ("fuse", "report"))
    t0 = time.time()
    summary = {}
    if "fuse" in steps:
        for w in which:
            for mod in mods:
                df = fuse_mod(w, mod, workers)
                if df is not None:
                    summary[f"{w}_{mod}_candidates"] = int(len(df))
    if "report" in steps:
        rep = report(workers)
        for mod in C.MODS:
            if mod in rep:
                summary[f"{mod}_oof_F1_TIoU_detector_only"] = rep[mod]["overall_vs_baseline"]["ours_oof"]["F1_TIoU"]
        if "combined_detector_only" in rep:
            summary["combined_score_detector_only"] = rep["combined_detector_only"]["score"]
    summary["runtime_sec"] = round(time.time() - t0, 1)
    print(json.dumps(summary, indent=1))
    # whole-stage DONE flag: full run, every (mod, arch, fold) part for oof+test, candidates for both mods
    if not C.SMOKE and "report" in steps:
        import stage2_detect as S
        complete = all(S.part_path(w, m, a, f).exists() for w in ("oof", "test") for m in C.MODS
                       for a in ("seg", "obb") for f in range(C.N_FOLDS)) and \
            all((b / "parts" / "candidates" / f"{m}.parquet").exists() for b in (C.OOF, C.TEST_PREDS) for m in C.MODS)
        if complete:
            C.mark_done(STAGE, summary)


if __name__ == "__main__":
    main()
