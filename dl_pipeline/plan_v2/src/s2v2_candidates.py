# -*- coding: utf-8 -*-
"""Stage 2 candidates of plan_v2 (SCHEMAS_V2.md section 6.3, WP-D): fuse the raw detector polygons into module
candidates with a corner-consensus geometry, an edge-refined variant and three-branch detector features.

    python src/s2v2_candidates.py --round 1 --mods IR --which oof,test --views orig --steps fuse
    python src/s2v2_candidates.py --round 2 --mods EO,IR --steps study
    python src/s2v2_candidates.py --round 2 --mods EO,IR --which oof,test --views orig,agc --steps fuse
    python src/s2v2_candidates.py --round 2 --steps report
    python src/s2v2_candidates.py --selftest        # CPU, < 60 s: EO re-fusion on 120 inherited v1 OOF images

IR  : sources = (strict fold model, branch seg|obb|obbg, tta). Rows with conf < min_score are dropped first, the
      membership is v1 `fuse`, the geometry `v2_corner.consensus` (`poly`), then `v2_corner.edge_refine`
      (`poly_er`); `poly_mean` keeps the v1 conf-weighted mean. Features follow v1 `_fold_feats` generalised to
      three branches, per fold model, then averaged with the v1 rules.
EO  : inherited. The v1 fusion is reproduced exactly from inherited/v1_eo_det_oof/*_det_raw_polys.parquet (file
      order, v1 folds, fuse over ALL rows, then drop clusters below min_score); clusters are matched one-to-one to
      the v1 candidates, whose columns are copied verbatim, and only the geometry columns are new.
Study: grid over the consensus parameters on the OOF `orig` clusters, a label-free clean-module proxy on OOF and
      test, and the decision which geometry Stage 5 may use (CKPT/corner_refiner/consensus_{MOD}.json).

Outputs: {oof,test_preds}/r1/candidates.parquet (round 1, IR), {oof,test_preds}/candidates.parquet (round 2 + EO),
per-(mod, view) parts under {oof,test_preds}/parts/candidates/, diagnostics/stage2_v2_report.json, STAGE_2.DONE
(report of round 2, full runs only). Every step is resumable: a part / study whose signature (source files, parameters,
image list) is unchanged is reused; `--force` recomputes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time

import numpy as np

import v2common as V

C = V.C
import stage2_candidates as SC  # noqa: E402  (v1: fuse, align_to, iou_1n, iou_pairs, _hulls, _mask_frac)
import stage2_data as D  # noqa: E402         (v1: quad_stats, _obj_quads, _parse_list)
import v2_corner as VC  # noqa: E402

STAGE = "STAGE_2"
VERSION = 4                                             # part of every signature: bump when the logic changes
EO_ARCHS = ("seg", "obb")
REPORT = V.DIAG / "stage2_v2_report.json"
ID_COLS = ["key", "split", "mod", "stem", "view", "domain", "cand_id", "fold", "fold_src"]
GEOM_COLS = ["poly", "poly_mean", "poly_er", "er_shift", "geom_fallback"]
BRANCH_COLS = [f"f_{a}_{b}" for a in ("panel", "anom", "src") for b in V.BRANCHES]
FEAT_COLS = (["n_src", "n_src_total", "f_vote", "f_vote_fold", "f_fold_frac"] + BRANCH_COLS
             + ["f_max_panel", "f_max_anom", "f_det_n", "f_arch_iou", "f_gray_iou", "area", "aspect", "rel_area",
                "mask_frac", "corner_std", "f_conf_max", "f_panel_mean", "f_anom_mean", "f_anom_ratio", "f_n_raw",
                "f_mean_iou", "f_overlap_max", "f_cover_hi", "f_conf_rank", "f_n_cand_img"])
TAIL_COLS = ["corner_mad_px", "n_trim", "pl_heldout", "round"]
CAND_COLS = ID_COLS + GEOM_COLS + FEAT_COLS + TAIL_COLS
OOF_COLS = ["gt_idx", "gt_iou", "gt_label", "gt_cause"]
INT_COLS = ("cand_id", "fold", "n_src", "n_src_total", "f_n_raw", "f_n_cand_img", "n_trim", "round")
BOOL_COLS = ("geom_fallback", "pl_heldout")
STR_COLS = ("key", "split", "mod", "stem", "view", "domain", "fold_src", "poly", "poly_mean", "poly_er")
HELDOUT_COLS = tuple(f"f_anom_{b}" for b in V.BRANCHES) + ("f_max_anom", "f_anom_mean", "f_anom_ratio", "f_det_n")
DET_N_THR = 0.25                                        # per-branch anomaly support counted by f_det_n
# v1 averaging rules: over ALL fold models (a model without a member contributes 0) ...
_MEAN_ALL = tuple(BRANCH_COLS) + ("f_max_panel", "f_max_anom", "f_conf_max", "f_panel_mean", "f_anom_mean", "f_det_n")
# ... and over the fold models that have a member (ratio / shape features, undefined without one)
_MEAN_PRESENT = ("f_anom_ratio", "corner_std", "f_mean_iou", "f_arch_iou", "f_gray_iou", "vote")


def log(msg: str) -> None:
    print(f"[s2v2_candidates] {msg}", flush=True)


def s2() -> dict:
    return V.cfg()["stage2"]


def cand_cfg() -> dict:
    c = s2()["candidates"]
    return {"fuse_iou": float(c["fuse_iou"]), "min_score": float(c["min_score"]),
            "min_member_area": float(c.get("min_member_area", 1.0))}


def ttas() -> list:
    return ["none", "hflip"] if s2().get("tta_hflip", True) else ["none"]


def n_workers(arg=None) -> int:
    import os
    w = int(arg) if arg else int(s2()["candidates"].get("workers", 16))
    return max(1, min(w, os.cpu_count() or 4))


# ============================================================================ sources and image lists
def raw_part_path(which: str, round: int, branch: str, fold: int, view: str = "orig"):
    """IR raw-polygon part of one fold model (section 6.2, `s2v2_detect.part_path`):
    (OOF|TEST)/parts/det_raw_polys/IR_{branch}_r{round}_f{k}[_agc].parquet."""
    base = V.OOF if which == "oof" else V.TEST
    return base / "parts" / "det_raw_polys" / f"IR_{branch}_r{round}_f{fold}{'_agc' if view == 'agc' else ''}.parquet"


def eo_raw_path(which: str):
    return V.inh(f"v1_eo_det_oof/{which}_det_raw_polys.parquet")


def eo_v1_cands_path(which: str):
    return V.inh(f"v1_eo_det_oof/{which}_candidates.parquet")


def expected_sources(which: str, mod: str, round: int, view: str) -> list:
    """Every (fold, branch, path) the fusion of this table needs (existing or not)."""
    if which not in ("oof", "test"):
        raise ValueError(f"which must be 'oof' or 'test', got {which!r}")
    if view not in V.VIEWS:
        raise ValueError(f"view must be one of {V.VIEWS}, got {view!r}")
    if mod == "EO":
        if view != "orig":
            raise ValueError("EO candidates exist for view 'orig' only")
        d = V.INH / "v1_eo_det_oof" / f"{which}_parts"
        return [(f, a, d / f"EO_{a}_f{f}.parquet") for f in range(V.n_folds()) for a in EO_ARCHS]
    if mod != "IR":
        raise ValueError(f"mod must be EO or IR, got {mod!r}")
    if which == "test" and view != "orig":
        raise ValueError("test rows are view 'orig' only (the AGC copy exists for train images)")
    if round not in (1, 2):
        raise ValueError(f"round must be 1 or 2, got {round!r}")
    if round == 1 and view != "orig":
        raise ValueError("round 1 has no agc view (infer_agc runs in round 2 only)")
    return [(f, b, raw_part_path(which, round, b, f, view)) for f in V.run_folds() for b in V.BRANCHES]


def available_sources(which: str, mod: str, round: int, view: str) -> list:
    """[(fold, branch, path)] of the raw-polygon parts PRESENT for this table (EO: the inherited v1 parts, branch =
    arch; the EO rows themselves are read from the merged inherited table, whose row order v1 `fuse` depends on)."""
    return [(f, b, p) for f, b, p in expected_sources(which, mod, round, view) if p.exists()]


def require_sources(which: str, mod: str, round: int, view: str) -> list:
    exp = expected_sources(which, mod, round, view)
    missing = [str(p) for _, _, p in exp if not p.exists()]
    if missing:
        step = "S0_setup (inherited links)" if mod == "EO" else V.producer_of(missing[0])
        raise FileNotFoundError(
            f"candidates {which}/{mod}/r{round}/{view}: {len(missing)} of {len(exp)} raw-polygon parts are missing "
            f"(produced by {step}); a fusion over some of the fold models is never written. First missing: "
            f"{missing[:3]}")
    return exp


def oof_stems(mod: str) -> list:
    """Train stems with OOF candidates. IR: the strict validation stems of the run's folds. EO: every train stem
    (smoke: the IR stems, so both modalities of an image exist)."""
    ir = sorted({s for f in V.run_folds() for s in V.fold_lists(f)[1]})
    if mod == "IR" or V.SMOKE:
        return ir
    return sorted(C.stems("train"))


def image_keys(which: str, mod: str) -> list:
    if which == "oof":
        return [C.key_of("train", mod, s) for s in oof_stems(mod)]
    return [C.key_of("test", mod, s) for s in V.test_stems()]


def gt_with_causes(mod: str) -> dict:
    """{key: [obj + 'cause']} of the train GT. Causes by BANK LOOKUP only (rule R10)."""
    from stage5_decide import cluster_of_sentence
    memo, out = {}, {}
    for key, objs in C.load_gt(mod).items():
        lst = []
        for o in objs:
            o = dict(o)
            if o["label"] != "solar_panel":
                r = (o.get("reason") or "", o["label"])
                if r not in memo:
                    memo[r] = cluster_of_sentence(r[0], r[1], allow_live=False)
                o["cause"] = memo[r]
            lst.append(o)
        out[key] = lst
    return out


def heldout_map(round: int) -> dict:
    """{test IR key: pl_fold} of the images whose anomaly features must come from the held-out fold model only
    (section 6.3): round 2, `pseudo.heldout_scoring`, images with `used_det` or with a pos / hardneg module.
    Empty when round 2 keeps the round-1 weights (`r2_skip`: no detector ever trained on a test image)."""
    if round != 2 or not s2()["pseudo"].get("heldout_scoring", True):
        return {}
    summ = V.PL_DIR / "summary.json"
    if not summ.exists():
        raise FileNotFoundError(f"{summ} missing - produced by step S2_pseudo (python src/s2v2_pseudo.py); the "
                                f"round-2 test candidates need it for the held-out scoring")
    if V.read_json(summ).get("r2_skip"):
        return {}
    im = V.load_df(V.PL_DIR / "images.parquet")
    pl = V.load_df(V.PL_DIR / "pseudo_labels_ir.parquet")
    keys = set(im.loc[im["used_det"].astype(bool), "key"]) | set(pl.loc[pl["pl_kind"].isin(["pos", "hardneg"]), "key"])
    return {k: int(V.pl_fold(C.parse_key(k)[2])) for k in sorted(keys)}


# ============================================================================ per-fold-model features (fork of v1)
def _fold_feats(mg: np.ndarray, fq_all, quads, aligned, conf, cls, src, src_branch, n_av: dict, n_tot: int,
                branches: tuple) -> dict:
    """Cluster features from the members `mg` of ONE fold model (v1 `_fold_feats` generalised to `branches`).
    Reference quad for the disagreement features: fq_all when the model's members are the whole cluster (OOF),
    else the conf-weighted mean of that model's aligned members."""
    best, rep = {}, {}
    for i in mg:
        s, c = int(src[i]), int(cls[i])
        if conf[i] > best.get((s, c), -1.0):
            best[(s, c)] = float(conf[i])
        if s not in rep or conf[i] > conf[rep[s]]:
            rep[s] = i
    present = sorted(rep)
    f = {"n_src": len(present), "n_raw": int(len(mg))}
    for b in branches:
        nav = n_av.get(b, 0)
        for c, nm in ((0, "panel"), (1, "anom")):
            tot = sum(v for (s, cl), v in best.items() if cl == c and src_branch[s] == b)
            f[f"f_{nm}_{b}"] = tot / nav if nav else 0.0
        f[f"f_src_{b}"] = (sum(src_branch[s] == b for s in present) / nav) if nav else 0.0
    f["f_det_n"] = float(sum(f[f"f_anom_{b}"] >= DET_N_THR for b in branches))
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
    reps = np.stack([SC.align_to(quads[rep[s]], ref) for s in present])
    rw = np.array([conf[rep[s]] for s in present])
    d2 = ((reps - ref[None]) ** 2).sum(axis=2).mean(axis=1)
    f["corner_std"] = float(math.sqrt(d2.mean()) / max(math.sqrt(C.poly_area(ref)), 1e-6))
    ious = SC.iou_1n(ref, reps)
    f["f_mean_iou"] = float((ious * rw).sum() / max(rw.sum(), 1e-9))

    def sub_quad(names):
        im = [i for i in mg if src_branch[src[i]] in names]
        if not im:
            return None
        w = np.maximum(conf[im], 1e-6)[:, None, None]
        return (np.stack([SC.align_to(quads[i], ref) for i in im]) * w).sum(0) / w.sum()

    qs, qo, qg, qd = sub_quad(("seg",)), sub_quad(("obb",)), sub_quad(("obbg",)), sub_quad(("seg", "obb"))
    f["f_arch_iou"] = float(SC.iou_1n(qs, qo[None])[0]) if qs is not None and qo is not None else float("nan")
    f["f_gray_iou"] = float(SC.iou_1n(qg, qd[None])[0]) if qg is not None and qd is not None else float("nan")
    return f


def _image_feats(cands: list, G: int) -> tuple:
    """v1 image-level features (rel_area, f_overlap_max, f_cover_hi, f_conf_rank per fold model over the candidates
    it has a member in, averaged over the models present; f_n_cand_img). `cands` are sorted by f_conf_max desc."""
    import shapely
    n = len(cands)
    Q = np.stack([r["fq"] for r in cands])
    Gm = SC._hulls(Q)
    areas = np.array([r["area"] for r in cands])
    PRES = np.stack([r["pres"] for r in cands])
    CONF = np.stack([r["conf_g"] for r in cands])
    tree = shapely.STRtree(Gm)
    ii, jj = tree.query(Gm, predicate="intersects")
    sel = ii != jj
    ii, jj = ii[sel], jj[sel]
    piou = SC.iou_pairs(Gm[ii], Gm[jj]) if len(ii) else np.zeros(0)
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
    return {c: v / npres for c, v in acc.items()}, int(round(sum(n_hi_g) / G)), Q


def _match_gt(rows: list, gt: list) -> None:
    """v1 OOF matching: best-IoU GT of any label per candidate (on `poly`), -1 when IoU < 0.1."""
    import shapely
    best_c = np.full(len(rows), -1)
    best_ci = np.zeros(len(rows))
    if rows and len(gt):
        Gg = np.array([C.to_shapely(o["points"]) for o in gt], dtype=object)
        Gc = SC._hulls(np.stack([C.poly_from_json(r["poly"]) for r in rows]))
        ci, gi = shapely.STRtree(Gg).query(Gc, predicate="intersects")
        if len(ci):
            v = SC.iou_pairs(Gc[ci], Gg[gi])
            for a, b, x in zip(ci, gi, v):
                if x > best_ci[a]:
                    best_ci[a], best_c[a] = x, b
    for r, b, x in zip(rows, best_c, best_ci):
        ok = b >= 0 and x >= 0.1
        r["gt_idx"] = int(b) if ok else -1
        r["gt_iou"] = float(x)
        r["gt_label"] = gt[b]["label"] if ok else None
        r["gt_cause"] = gt[b].get("cause") if ok else None


# ============================================================================ IR image
def _ir_fuse(job: dict):
    """min_score filter -> v1 fuse. -> (quads, conf, cls, src, assign, fused, aligned) or None without rows."""
    cc = job["cand"]
    quads, conf = np.asarray(job["quads"], np.float64).reshape(-1, 4, 2), np.asarray(job["conf"], np.float64)
    cls, src = np.asarray(job["cls"], np.int64), np.asarray(job["src"], np.int64)
    ok = np.isfinite(quads).all(axis=(1, 2)) & np.isfinite(conf) & (conf >= cc["min_score"])
    quads, conf, cls, src = quads[ok], conf[ok], cls[ok], src[ok]
    if not len(quads):
        return None
    assign, fused, aligned = SC.fuse(quads, conf, cc["fuse_iou"])
    return quads, conf, cls, src, assign, fused, aligned


def _edge_image(job: dict):
    """Grey image the edge refinement runs on: IR = the view's gray, EO = BT.601 luma of the raw image."""
    if not job["edge"].get("enable", True):
        return None
    if job["mod"] == "IR":
        return V.load_ir(V.view_kind("gray", job["view"]), job["split"], job["stem"])
    return VC.luma(C.read_rgb(C.raw_path(job["split"], "EO", job["stem"])))


def _process_ir(job: dict) -> list:
    cc, corner, edge = job["cand"], job["corner"], job["edge"]
    key, split, stem, view = job["key"], job["split"], job["stem"], job["view"]
    sources = job["sources"]
    n_tot = len(sources)
    src_branch = np.array([b for _, b, _ in sources])
    src_fold = np.array([int(f) for f, _, _ in sources])
    fold_ids = sorted(set(src_fold.tolist()))
    G = max(len(fold_ids), 1)
    fsrc = {g: np.flatnonzero(src_fold == g) for g in fold_ids}
    n_av = {g: {b: int((src_branch[fsrc[g]] == b).sum()) for b in V.BRANCHES} for g in fold_ids}
    hf = job.get("heldout_fold")
    heldout = hf is not None and hf in fold_ids
    rows = []
    fz = _ir_fuse(job)
    cands = []
    if fz is not None:
        quads, conf, cls, src, assign, fused, aligned = fz
        mem_fold = src_fold[src]
        for k in range(len(fused)):
            mem = np.nonzero(assign == k)[0]
            pm = C.order_quad(fused[k])
            if not np.isfinite(pm).all() or C.poly_area(pm) < cc["min_member_area"]:
                continue                                    # degenerate cluster: no usable quad at all
            fq, info = VC.consensus(aligned[mem], conf[mem], src[mem], src_branch[src[mem]], fused[k], corner)
            area = C.poly_area(fq)
            _, asp, _ = D.quad_stats(fq)
            pres = np.zeros(G, bool)
            conf_g = np.zeros(G)
            per = {}
            for gi, g in enumerate(fold_ids):
                mg = mem[mem_fold[mem] == g]
                if not len(mg):
                    continue
                # reference of the disagreement features = the model's conf-weighted MEAN quad (v1 rule), never
                # the consensus quad: a test cluster is described per fold model against that model's mean, so
                # an OOF cluster (one model) must use its mean too or corner_std / f_mean_iou shift OOF vs test
                pf = _fold_feats(mg, pm if len(mg) == len(mem) else None, quads, aligned, conf, cls, src, src_branch,
                                 n_av[g], len(fsrc[g]), V.BRANCHES)
                pres[gi], conf_g[gi] = True, pf["f_conf_max"]
                per[g] = pf
            f = {c: float(sum(pf[c] for pf in per.values()) / G) for c in _MEAN_ALL}
            for c in _MEAN_PRESENT:
                v = np.array([pf[c] for pf in per.values()], dtype=np.float64)
                f[c] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
            if heldout:                                     # anomaly evidence of the one model that never saw it
                ph = per.get(hf)
                for c in HELDOUT_COLS:
                    f[c] = float(ph[c]) if ph is not None else 0.0
            cands.append({"fq": fq, "pm": pm, "info": info, "n_src": int(sum(pf["n_src"] for pf in per.values())),
                          "f_n_raw": int(round(sum(pf["n_raw"] for pf in per.values()) / G)), "area": area,
                          "aspect": asp, "pres": pres, "conf_g": conf_g, "f_fold_frac": float(pres.sum() / G),
                          "f_vote_fold": f.pop("vote"), **f})
    if cands:
        cands.sort(key=lambda r: -r["f_conf_max"])
        img, n_hi, Q = _image_feats(cands, G)
        mfrac = SC._mask_frac(V.load_mask(split, "IR", stem), Q)
        gray = _edge_image(job)
        for cid, r in enumerate(cands):
            er, sh = VC.edge_refine(r["fq"], gray, edge)
            row = {"key": key, "split": split, "mod": "IR", "stem": stem, "view": view, "domain": job["domain"],
                   "cand_id": cid, "fold": int(job["fold"]), "fold_src": "strict",
                   "poly": C.poly_to_json(r["fq"]), "poly_mean": C.poly_to_json(r["pm"]),
                   "poly_er": C.poly_to_json(er), "er_shift": float(np.abs(sh).mean()),
                   "geom_fallback": bool(r["info"]["used_ref"]),
                   "n_src": int(r["n_src"]), "n_src_total": n_tot, "f_vote": r["n_src"] / max(n_tot, 1),
                   "f_vote_fold": r["f_vote_fold"], "f_fold_frac": r["f_fold_frac"],
                   "area": r["area"], "aspect": r["aspect"], "rel_area": float(img["rel_area"][cid]),
                   "mask_frac": float(mfrac[cid]), "f_n_raw": r["f_n_raw"],
                   "f_overlap_max": float(img["f_overlap_max"][cid]), "f_cover_hi": float(img["f_cover_hi"][cid]),
                   "f_conf_rank": float(img["f_conf_rank"][cid]), "f_n_cand_img": n_hi,
                   "corner_mad_px": float(r["info"]["corner_mad_px"]), "n_trim": int(r["info"]["n_trim"]),
                   "pl_heldout": bool(heldout), "round": int(job["round"])}
            for c in BRANCH_COLS + ["f_max_panel", "f_max_anom", "f_det_n", "f_arch_iou", "f_gray_iou", "corner_std",
                                    "f_conf_max", "f_panel_mean", "f_anom_mean", "f_anom_ratio", "f_mean_iou"]:
                row[c] = r[c]
            rows.append(row)
    if job.get("gt") is not None:
        _match_gt(rows, job["gt"])
    return rows


# ============================================================================ EO image (inherited re-fusion)
def _eo_fuse(rows, v1_cands, cc: dict) -> dict:
    """v1 fusion of one EO image + one-to-one matching of its clusters to the v1 candidates.
    -> {matched: bool, why, pairs [(v1 row position, member indices, cluster id)], quads, conf, src, arch, fold,
    fused, aligned}."""
    import shapely
    n = len(rows)
    out = {"matched": False, "why": "", "pairs": []}
    if n:
        quads = np.stack([np.asarray(json.loads(p), dtype=np.float64) for p in rows["poly"]]).reshape(-1, 4, 2)
        conf = rows["conf"].to_numpy(np.float64)
        sk = list(zip(rows["fold"].astype(int), rows["arch"].astype(str), rows["tta"].astype(str)))
        sidx = {}
        src = np.array([sidx.setdefault(s, len(sidx)) for s in sk], dtype=np.int64)
        arch = np.array([s[1] for s in sk])
        fold = np.array([s[0] for s in sk], dtype=np.int64)
        assign, fused, aligned = SC.fuse(quads, conf, cc["fuse_iou"])     # over ALL rows (no pre-filter) ...
        kept = [(k, np.nonzero(assign == k)[0]) for k in range(len(fused))]
        kept = [(k, m) for k, m in kept if float(conf[m].max()) >= cc["min_score"]]   # ... THEN the min_score drop
        out.update(quads=quads, conf=conf, src=src, arch=arch, fold=fold, fused=fused, aligned=aligned)
    else:
        kept = []
    if len(kept) != len(v1_cands):
        out["why"] = f"{len(kept)} clusters vs {len(v1_cands)} v1 candidates"
        return out
    if not kept:
        out["matched"] = True
        return out
    FQ = SC._hulls(np.stack([C.order_quad(fused[k]) for k, _ in kept]))
    VQ = SC._hulls(np.stack([C.poly_from_json(p) for p in v1_cands["poly"]]))
    ci, vi = shapely.STRtree(VQ).query(FQ, predicate="intersects")
    best = np.full(len(kept), -1)
    best_iou = np.zeros(len(kept))
    if len(ci):
        v = SC.iou_pairs(FQ[ci], VQ[vi])
        for a, b, x in zip(ci, vi, v):
            if x > best_iou[a]:
                best_iou[a], best[a] = x, b
    if (best < 0).any() or (best_iou < 0.9).any():
        out["why"] = f"{int(((best < 0) | (best_iou < 0.9)).sum())} clusters without a v1 candidate at IoU >= 0.9"
        return out
    if len(set(best.tolist())) != len(kept):
        out["why"] = "cluster -> v1 candidate matching is not one-to-one"
        return out
    out["matched"] = True
    out["pairs"] = [(int(b), m, k) for (k, m), b in zip(kept, best)]
    return out


def _eo_det_n(mem, conf, cls_anom, src, arch, fold, n_models: int, n_src_arch: dict) -> float:
    """f_det_n of an EO cluster: mean over the fold models of #archs whose anomaly support >= DET_N_THR."""
    tot = 0.0
    for g in set(fold[mem].tolist()):
        mg = mem[fold[mem] == g]
        for a in EO_ARCHS:
            best = {}
            for i in mg:
                if cls_anom[i] and arch[i] == a and conf[i] > best.get(int(src[i]), -1.0):
                    best[int(src[i])] = float(conf[i])
            nav = n_src_arch.get(a, 0)
            tot += float(nav > 0 and sum(best.values()) / nav >= DET_N_THR)
    return tot / max(n_models, 1)


def eo_refuse_image(rows, v1_cands, cfg: dict, img_gray=None, corner: dict | None = None):
    """Inherited EO candidates of ONE image with the v2 geometry columns (section 6.3, EO rule).

    rows: that image's inherited raw polygons in FILE ORDER, already restricted to the sources v1 used (OOF: the v1
    fold model), columns fold, arch, tta, label, conf, poly. v1_cands: the image's v1 candidate rows. cfg: V.cfg()
    (reads stage2.candidates / corner / edge_refine); `corner` overrides the consensus parameters (study result);
    `img_gray`: luma image for the edge refinement (None -> poly_er = poly).
    -> (df, fallback): every v1 column verbatim + poly_mean (= v1 poly), poly, poly_er, er_shift, geom_fallback,
    f_*_obbg = 0.0, f_det_n, f_gray_iou = NaN, corner_mad_px, n_trim. fallback = the re-fusion did not reproduce the
    v1 candidates of the image: all its rows keep poly = poly_er = poly_mean and geom_fallback = True."""
    st = cfg["stage2"]
    cc = {"fuse_iou": float(st["candidates"]["fuse_iou"]), "min_score": float(st["candidates"]["min_score"])}
    if corner is None:
        corner = {k: st["corner"][k] for k in VC.CORNER_KEYS}
        corner["min_member_area"] = float(st["candidates"].get("min_member_area", 1.0))
    edge = dict(st["edge_refine"])
    df = v1_cands.reset_index(drop=True).copy()
    n = len(df)
    fz = _eo_fuse(rows, df, cc)
    fallback = not fz["matched"]
    poly_mean = df["poly"].astype(str).tolist()
    poly, poly_er = list(poly_mean), list(poly_mean)
    er_shift, mad, n_trim = np.zeros(n), np.zeros(n), np.zeros(n, np.int64)
    det_n = ((df["f_anom_seg"].to_numpy(np.float64) >= DET_N_THR).astype(np.float64)
             + (df["f_anom_obb"].to_numpy(np.float64) >= DET_N_THR)) if n else np.zeros(0)
    if not fallback and n:
        anom = (rows["label"].to_numpy() != "solar_panel")
        n_tta = max(len(set(rows["tta"].astype(str))), 1)   # sources of one arch of one fold model
        n_src_arch = {a: n_tta for a in EO_ARCHS}
        n_tot = df["n_src_total"].to_numpy(np.float64)
        for vi, mem, k in fz["pairs"]:
            q, info = VC.consensus(fz["aligned"][mem], fz["conf"][mem], fz["src"][mem], fz["arch"][mem],
                                   fz["fused"][k], corner)
            mad[vi], n_trim[vi] = info["corner_mad_px"], info["n_trim"]
            if not info["used_ref"]:                        # else the row keeps the v1 quad string verbatim
                poly[vi] = C.poly_to_json(q)
            er, sh = VC.edge_refine(q, img_gray, edge) if img_gray is not None else (q, np.zeros(4))
            poly_er[vi] = C.poly_to_json(er) if np.any(sh != 0) else poly[vi]
            er_shift[vi] = float(np.abs(sh).mean())
            n_models = max(int(round(n_tot[vi] / (len(EO_ARCHS) * n_tta))), 1)    # OOF 1, test 5
            det_n[vi] = _eo_det_n(mem, fz["conf"], anom, fz["src"], fz["arch"], fz["fold"], n_models, n_src_arch)
    df["poly_mean"] = poly_mean
    df["poly"] = poly
    df["poly_er"] = poly_er
    df["er_shift"] = er_shift
    df["geom_fallback"] = bool(fallback)
    for a in ("panel", "anom", "src"):
        df[f"f_{a}_obbg"] = 0.0
    df["f_det_n"] = det_n
    df["f_gray_iou"] = float("nan")
    df["corner_mad_px"] = mad
    df["n_trim"] = n_trim
    df.attrs["why"] = fz["why"]
    return df, fallback


def _process_eo(job: dict) -> list:
    df, fb = eo_refuse_image(job["rows"], job["v1"], job["cfg"], _edge_image(job) if len(job["v1"]) else None,
                             job["corner"])
    if fb:
        print(f"[s2v2_candidates] WARN EO re-fusion mismatch {job['key']}: {df.attrs.get('why')} -> v1 geometry kept",
              flush=True)
    df["view"], df["domain"] = "orig", "EO"
    df["fold"], df["fold_src"] = int(job["fold"]), "v1"
    df["pl_heldout"], df["round"] = False, 0
    cols = CAND_COLS + (OOF_COLS if job["split"] == "train" else [])
    return df[cols].to_dict("records")


def process_image(job: dict) -> list:
    """Candidate rows (dicts with the columns of the section-6.3 schema) of one image job of `build_jobs`."""
    import cv2
    cv2.setNumThreads(1)
    return _process_eo(job) if job["mod"] == "EO" else _process_ir(job)


# ============================================================================ jobs
def _load_ir_raw(sources: list):
    import pandas as pd
    cols = ["key", "fold", "branch", "tta", "label", "conf", "poly"]
    dfs = []
    for f, b, p in sources:
        d = pd.read_parquet(p)
        missing = [c for c in cols if c not in d.columns]
        if missing:
            raise KeyError(f"{p}: raw-polygon part lacks columns {missing} (section 6.2 schema)")
        if len(d):
            bad = d[(d["fold"].astype(int) != f) | (d["branch"] != b)]
            if len(bad):
                raise ValueError(f"{p}: {len(bad)} rows whose fold / branch differ from the file name")
            dfs.append(d[cols])
    if not dfs:
        return pd.DataFrame(columns=cols)
    return pd.concat(dfs, ignore_index=True)


def build_jobs(which: str, mod: str, round: int, view: str, corner: dict | None = None, edge: dict | None = None,
               keys: list | None = None, with_gt: bool | None = None) -> list:
    """One job per image of the table (images without raw polygons included: they yield no rows).
    corner / edge: parameter overrides (default: round 1 -> v2.yaml, round 2 -> `v2_corner.load_params(mod)`).
    keys: restrict to these image keys (selftest). with_gt: attach the GT (default: OOF)."""
    import pandas as pd
    split = "train" if which == "oof" else "test"
    sources = require_sources(which, mod, round, view)
    if corner is None:
        corner = VC.load_params(mod) if round == 2 else VC.default_params()
    edge = VC.edge_params() if edge is None else edge
    cc = cand_cfg()
    all_keys = image_keys(which, mod)
    if keys is not None:                                    # explicit list (selftest): any image of the split
        universe = {C.key_of(split, mod, s) for s in C.stems(split)}
        unknown = sorted(set(keys) - universe)
        if unknown:
            raise ValueError(f"build_jobs: keys outside the {split}/{mod} images, e.g. {unknown[:3]}")
        all_keys = list(keys)
    with_gt = (which == "oof") if with_gt is None else with_gt
    jobs = []
    if mod == "EO":
        raw = pd.read_parquet(eo_raw_path(which), columns=["key", "mod", "fold", "arch", "tta", "label", "conf", "poly"])
        raw = raw[raw["mod"] == "EO"]                      # boolean filter: FILE ORDER is preserved (v1 tie order)
        v1c = pd.read_parquet(eo_v1_cands_path(which))
        v1c = v1c[v1c["mod"] == "EO"]
        kset = set(all_keys)
        raw, v1c = raw[raw["key"].isin(kset)], v1c[v1c["key"].isin(kset)]
        graw = dict(tuple(raw.groupby("key", sort=False)))
        gv1 = dict(tuple(v1c.groupby("key", sort=False)))
        v1f = V.v1_fold_of()
        gt = C.load_gt("EO") if with_gt and which == "oof" else None
        cfg = {"stage2": {"candidates": dict(s2()["candidates"]), "corner": dict(s2()["corner"]),
                          "edge_refine": dict(edge)}}
        empty_raw, empty_v1 = raw.iloc[:0], v1c.iloc[:0]
        for key in all_keys:
            _, _, stem = C.parse_key(key)
            r = graw.get(key, empty_raw)
            fold = -1
            if which == "oof":
                fold = int(v1f[stem])
                r = r[r["fold"].astype(int) == fold]       # v1 build_jobs: only the image's v1 fold model
            v = gv1.get(key, empty_v1).sort_values("cand_id", kind="stable")
            jobs.append({"key": key, "split": split, "mod": "EO", "stem": stem, "view": "orig", "domain": "EO",
                         "round": 0, "fold": fold, "rows": r.drop(columns=["key", "mod"]).reset_index(drop=True),
                         "v1": v.reset_index(drop=True), "cfg": cfg, "corner": corner, "edge": edge, "cand": cc,
                         "gt": gt[key] if gt is not None else None})
        return jobs
    raw = _load_ir_raw(sources)
    groups = dict(tuple(raw.groupby("key", sort=False))) if len(raw) else {}
    tt = ttas()
    folds = sorted({f for f, _, _ in sources})
    by_fold = {f: [(f, b, t) for b in V.BRANCHES for t in tt] for f in folds}
    all_sources = [s for f in folds for s in by_fold[f]]
    fo = V.fold_of()
    gt = gt_with_causes("IR") if with_gt and which == "oof" else None
    held = heldout_map(round) if which == "test" else {}
    for key in all_keys:
        _, _, stem = C.parse_key(key)
        if which == "oof":
            fold = int(fo[stem])
            if fold not in by_fold:
                raise KeyError(f"build_jobs: {key} belongs to strict fold {fold}, which has no raw-polygon part")
            srcs = by_fold[fold]
        else:
            fold, srcs = -1, all_sources
        sidx = {s: i for i, s in enumerate(srcs)}
        g = groups.get(key)
        if g is not None and len(g):
            sk = list(zip(g["fold"].astype(int), g["branch"].astype(str), g["tta"].astype(str)))
            unknown = sorted({s for s in sk if s not in sidx})
            if unknown:                                     # OOF: a model of another fold predicted this image
                raise ValueError(f"build_jobs: {key} has raw polygons of sources {unknown[:3]} outside its "
                                 f"{'strict-fold model' if which == 'oof' else 'fold models'} "
                                 f"({sorted(set(s[0] for s in srcs))} x {V.BRANCHES} x {tt})")
            quads = (np.stack([np.asarray(json.loads(p), dtype=np.float64) for p in g["poly"]]).reshape(-1, 4, 2)
                     if len(g) else np.zeros((0, 4, 2)))
            src = np.array([sidx[s] for s in sk], dtype=np.int64)
            cls = (g["label"].to_numpy() == "hotspot").astype(np.int64)
            conf = g["conf"].to_numpy(np.float64)
        else:
            quads, src, cls, conf = np.zeros((0, 4, 2)), np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
        jobs.append({"key": key, "split": split, "mod": "IR", "stem": stem, "view": view,
                     "domain": V.domain_of(key, view), "round": int(round), "fold": fold, "sources": srcs,
                     "quads": quads, "src": src, "cls": cls, "conf": conf, "corner": corner, "edge": edge,
                     "cand": cc, "heldout_fold": held.get(key), "gt": gt[key] if gt is not None else None})
    return jobs


def _job_size(j: dict) -> int:
    if "rows" in j:
        return len(j["rows"])
    return len(j["conf"]) if "conf" in j else 0


def _run_pool(fn, jobs: list, workers: int) -> list:
    """Ordered results of fn over jobs (big images first for load balance, results returned in job order)."""
    if not jobs:
        return []
    order = sorted(range(len(jobs)), key=lambda i: -_job_size(jobs[i]))
    if workers <= 1 or len(jobs) < 4:
        res = [fn(jobs[i]) for i in order]
    else:
        with V.pool(min(workers, len(jobs))) as ex:
            res = list(ex.imap(fn, [jobs[i] for i in order], chunksize=1))
    out = [None] * len(jobs)
    for i, r in zip(order, res):
        out[i] = r
    return out


def typed_frame(rows: list, which: str):
    """Rows -> DataFrame with the schema's column order and dtypes (also for an empty table)."""
    import pandas as pd
    return cast_frame(pd.DataFrame(rows, columns=CAND_COLS + (OOF_COLS if which == "oof" else [])), which)


def cast_frame(df, which: str):
    """Schema column order + dtypes, sorted by (key, view, cand_id)."""
    cols = CAND_COLS + (OOF_COLS if which == "oof" else [])
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"candidates frame lacks columns {missing}")
    df = df[cols].copy()
    for c in cols:
        if c in INT_COLS or c == "gt_idx":
            df[c] = df[c].astype("int64")
        elif c in BOOL_COLS:
            df[c] = df[c].astype(bool)
        elif c in STR_COLS or c in ("gt_label", "gt_cause"):
            df[c] = df[c].astype(object)
        else:
            df[c] = df[c].astype("float64")
    return df.sort_values(["key", "view", "cand_id"], kind="stable").reset_index(drop=True)


def fuse_table(which: str, mod: str, round: int, view: str, workers: int, corner: dict | None = None,
               edge: dict | None = None):
    """The candidates of one (which, mod, round, view) as a DataFrame (nothing is written). EO: exits 1 when the
    share of images whose re-fusion does not reproduce v1 exceeds candidates.eo_fallback_max."""
    with V.timed(f"stage2v2/candidates/{which} {mod} r{round} {view}"):
        jobs = build_jobs(which, mod, round, view, corner=corner, edge=edge)
        n_raw = sum(_job_size(j) for j in jobs)
        res = _run_pool(process_image, jobs, workers)
        df = typed_frame([r for rr in res for r in rr], which)
    n_img = len(jobs)
    info = {"n_images": n_img, "n_raw": int(n_raw), "n_rows": int(len(df))}
    if mod == "EO":
        n_fb = int(df.groupby("key")["geom_fallback"].any().sum()) if len(df) else 0
        share = n_fb / max(n_img, 1)
        info.update(n_fallback_images=n_fb, fallback_share=round_(share))
        lim = float(s2()["candidates"]["eo_fallback_max"])
        if share > lim:
            raise SystemExit(f"[s2v2_candidates] FAIL: EO {which} re-fusion reproduces v1 on only "
                             f"{n_img - n_fb}/{n_img} images (geom_fallback share {share:.4f} > "
                             f"candidates.eo_fallback_max {lim}); the inherited raw polygons and candidates do not "
                             f"belong together")
    else:
        info["n_heldout_images"] = int(sum(j.get("heldout_fold") is not None for j in jobs))
        info["n_consensus_ref"] = int(df["geom_fallback"].sum())
    df.attrs["info"] = info
    log(f"{which} {mod} r{round} {view}: {n_img} images, {n_raw} raw polys -> {len(df)} candidates "
        f"({len(df) / max(n_img, 1):.1f}/img) {info}")
    return df


def round_(x, n: int = 5):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


# ============================================================================ parts, signatures, merge
def _stat(p) -> list:
    st = p.stat()                                           # follows symlinks (inherited files)
    return [p.name, int(st.st_size), int(st.st_mtime_ns)]


def signature(which: str, mod: str, round: int, view: str, corner: dict, edge: dict) -> str:
    """Hash of everything a part depends on: source files (name, size, mtime), parameters, image list, held-out
    map, code version."""
    srcs = [_stat(p) for _, _, p in require_sources(which, mod, round, view)]
    if mod == "EO":
        srcs += [_stat(eo_raw_path(which)), _stat(eo_v1_cands_path(which))]
    held = heldout_map(round) if (mod == "IR" and which == "test") else {}
    blob = {"v": VERSION, "which": which, "mod": mod, "round": round, "view": view, "sources": srcs,
            "corner": VC.encode_params(corner), "edge": edge, "cand": cand_cfg(), "tta": ttas(),
            "keys": image_keys(which, mod), "heldout": held}
    return hashlib.sha1(json.dumps(blob, sort_keys=True, default=str).encode()).hexdigest()


def part_path(which: str, mod: str, round: int, view: str):
    base = V.OOF if which == "oof" else V.TEST
    return base / "parts" / "candidates" / f"r{round}_{mod}_{view}.parquet"


def _params_for(mod: str, round: int) -> tuple:
    return (VC.load_params(mod) if round == 2 else VC.default_params()), VC.edge_params()


def part_fresh(which: str, mod: str, round: int, view: str) -> bool:
    p = part_path(which, mod, round, view)
    meta = p.with_suffix(".json")
    if not (p.exists() and meta.exists()):
        return False
    corner, edge = _params_for(mod, round)
    return V.read_json(meta).get("signature") == signature(which, mod, round, view, corner, edge)


def write_part(df, which: str, mod: str, round: int, view: str, corner: dict, edge: dict) -> None:
    p = part_path(which, mod, round, view)
    meta = p.with_suffix(".json")
    if meta.exists():
        V.guard_write(meta).unlink()                        # never a fresh-looking meta next to a half-written part
    V.save_df(df, p)
    V.write_json(meta, {"signature": signature(which, mod, round, view, corner, edge),
                        "time": time.strftime("%Y-%m-%d %H:%M:%S"), **df.attrs.get("info", {})})


def expected_parts(which: str, round: int) -> list:
    """(mod, view) parts of the merged table: round 1 = IR orig; round 2 = EO + IR orig (+ IR agc for OOF)."""
    if round == 1:
        return [("IR", "orig")]
    return [("EO", "orig"), ("IR", "orig")] + ([("IR", "agc")] if which == "oof" else [])


def merge(which: str, round: int):
    """parts -> (OOF|TEST)/[r1/]candidates.parquet. Refuses (exit 1) when a part is missing or stale."""
    import pandas as pd
    bad = [f"{m}/{v}" for m, v in expected_parts(which, round) if not part_fresh(which, m, round, v)]
    out = V.tbl(which, "candidates", 1 if round == 1 else None)
    if bad:
        raise SystemExit(f"[s2v2_candidates] FAIL: {out} not written - parts {bad} of {which} round {round} are "
                         f"missing or older than their sources / parameters. Re-run the fuse step with the mods and "
                         f"views of section 10 (round 1: --mods IR --views orig; round 2: --mods EO,IR --views "
                         f"orig,agc).")
    if merged_fresh(which, round):                          # no rewrite: later stages key their resume on this file
        log(f"merged {out}: up to date (not older than its parts) -> reuse")
        return V.load_df(out)
    dfs = [pd.read_parquet(part_path(which, m, round, v)) for m, v in expected_parts(which, round)]
    df = typed_frame([], which) if not any(len(d) for d in dfs) else \
        cast_frame(pd.concat([d for d in dfs if len(d)], ignore_index=True), which)
    dup = int(df.duplicated(["key", "view", "cand_id"]).sum())
    if dup:
        raise SystemExit(f"[s2v2_candidates] FAIL: {dup} duplicated (key, view, cand_id) rows while merging {out}")
    V.save_df(df, out)
    log(f"merged {out}: {len(df)} rows {table_counts(df)}")
    return df


def merged_fresh(which: str, round: int) -> bool:
    """The merged table exists and is not older than any of its parts (parts are always written before the merge;
    a part rewritten later - new fuse, new study - makes the table stale)."""
    out = V.tbl(which, "candidates", 1 if round == 1 else None)
    parts = [part_path(which, m, round, v) for m, v in expected_parts(which, round)]
    if not out.exists() or not all(p.exists() for p in parts):
        return False
    t = out.stat().st_mtime_ns
    return all(p.stat().st_mtime_ns <= t for p in parts)


def table_counts(df) -> dict:
    """{"MOD/view": rows} (string keys: the CLI summary is printed as JSON)."""
    return {f"{m}/{v}": int(n) for (m, v), n in df.groupby(["mod", "view"]).size().items()} if len(df) else {}


def invalidate_stage_flag() -> None:
    """A rebuilt round-2 table makes a previous STAGE_2.DONE a lie until the report step re-validates it."""
    f = V.LOGS / f"{STAGE}.DONE"
    if not V.SMOKE and f.exists():
        V.guard_write(f).unlink()
        log(f"removed {f} (Stage-2 tables are being rebuilt)")


def step_fuse(round: int, mods: list, which: list, views: list, workers: int, force: bool) -> dict:
    summary = {}
    for w in which:
        todo = []
        for m, v in expected_parts(w, round):
            if m not in mods or (m == "IR" and v not in views):
                continue
            if not force and part_fresh(w, m, round, v):
                log(f"{w} {m} r{round} {v}: part is up to date -> reuse")
                continue
            todo.append((m, v))
        if todo and round == 2:
            invalidate_stage_flag()
        for m, v in todo:
            corner, edge = _params_for(m, round)
            df = fuse_table(w, m, round, v, workers, corner, edge)
            write_part(df, w, m, round, v, corner, edge)
        df = merge(w, round)
        summary[f"{w}_candidates"] = table_counts(df)
    return summary


# ============================================================================ study
def study_grid(base: dict) -> list:
    """Consensus parameter sets of the study (stage2.corner.study); the defaults are always among them."""
    st = s2()["corner"]["study"]
    grid, seen = [], set()

    def add(tk, wp, ws):
        p = dict(base)
        p["trim_k"], p["weight_pow"] = float(tk), float(wp)
        p["arch_w"] = dict(base["arch_w"], seg=float(ws))
        k = json.dumps(VC.encode_params(p), sort_keys=True)
        if k not in seen:
            seen.add(k)
            grid.append(p)

    add(base["trim_k"], base["weight_pow"], base["arch_w"].get("seg", 1.0))       # index 0 = the defaults
    for tk in st["trim_k"]:
        for wp in st["weight_pow"]:
            for ws in st["arch_w_seg"]:
                add(tk, wp, ws)
    return grid


def _study_image(job: dict) -> np.ndarray:
    """-> (len(grid) + 1, 3) sums of [r, corner_px, 1] over the image's clusters matched to a GT at IoU >= 0.5.
    Row g = consensus with grid[g]; the last row = the v1 mean quad."""
    import cv2
    import shapely
    cv2.setNumThreads(1)
    grid = job["grid"]
    out = np.zeros((len(grid) + 1, 3))
    gt = job.get("gt") or []
    if not gt:
        return out
    items = []                                              # (aligned, conf, src, branch, ref, gt quad)
    if job["mod"] == "EO":
        v1 = job["v1"]
        fz = _eo_fuse(job["rows"], v1, job["cand"])
        if not fz["matched"]:
            return out
        gi, giou = v1["gt_idx"].to_numpy(np.int64), v1["gt_iou"].to_numpy(np.float64)
        for vi, mem, k in fz["pairs"]:
            if gi[vi] >= 0 and giou[vi] >= 0.5:
                items.append((fz["aligned"][mem], fz["conf"][mem], fz["src"][mem], fz["arch"][mem], fz["fused"][k],
                              D._obj_quads([gt[int(gi[vi])]])[0]))
    else:
        fz = _ir_fuse(job)
        if fz is None:
            return out
        quads, conf, cls, src, assign, fused, aligned = fz
        src_branch = np.array([b for _, b, _ in job["sources"]])
        ks = [k for k in range(len(fused)) if np.isfinite(fused[k]).all()
              and C.poly_area(fused[k]) >= job["cand"]["min_member_area"]]
        if not ks:
            return out
        Gc = SC._hulls(np.stack([C.order_quad(fused[k]) for k in ks]))
        Gg = np.array([C.to_shapely(o["points"]) for o in gt], dtype=object)
        ci, gj = shapely.STRtree(Gg).query(Gc, predicate="intersects")
        best, best_iou = np.full(len(ks), -1), np.zeros(len(ks))
        if len(ci):
            for a, b, x in zip(ci, gj, SC.iou_pairs(Gc[ci], Gg[gj])):
                if x > best_iou[a]:
                    best_iou[a], best[a] = x, b
        for a, k in enumerate(ks):
            if best[a] >= 0 and best_iou[a] >= 0.5:
                mem = np.nonzero(assign == k)[0]
                items.append((aligned[mem], conf[mem], src[mem], src_branch[src[mem]], fused[k],
                              D._obj_quads([gt[int(best[a])]])[0]))
    for al, cf, sr, br, ref, gq in items:
        m = VC.corner_metrics(C.order_quad(ref), gq)
        out[-1] += (m["r"], m["corner_px"], 1.0)
        for g, p in enumerate(grid):
            q, _ = VC.consensus(al, cf, sr, br, ref, p)
            m = VC.corner_metrics(q, gq)
            out[g] += (m["r"], m["corner_px"], 1.0)
    return out


def geom_metrics(df, mod: str, view: str = "orig") -> dict:
    """OOF per-corner metrics of poly_mean / poly / poly_er against the matched GT (rows with gt_iou >= 0.5)."""
    d = df[(df["mod"] == mod) & (df["view"] == view) & (df["gt_idx"] >= 0) & (df["gt_iou"] >= 0.5)]
    out = {"n": int(len(d))}
    if not len(d):
        return out
    gt = C.load_gt(mod)
    acc = {s: [] for s in ("mean", "consensus", "edge")}
    for key, g in d.groupby("key", sort=False):
        objs = gt[key]
        for gi, pm, p, pe in zip(g["gt_idx"], g["poly_mean"], g["poly"], g["poly_er"]):
            gq = D._obj_quads([objs[int(gi)]])[0]
            for s, x in (("mean", pm), ("consensus", p), ("edge", pe)):
                m = VC.corner_metrics(C.poly_from_json(x), gq)
                acc[s].append((m["r"], m["iou"], m["corner_px"], m["corner_px_max"], m["area_ratio"]))
    for s, v in acc.items():
        a = np.asarray(v, dtype=np.float64)
        out[s] = {"mean_r": round_(a[:, 0].mean()), "mean_iou": round_(a[:, 1].mean()),
                  "corner_px": round_(np.nanmean(a[:, 2]), 4), "corner_px_p90": round_(np.nanpercentile(a[:, 2], 90), 4),
                  "corner_px_max_mean": round_(np.nanmean(a[:, 3]), 4), "area_ratio": round_(np.nanmean(a[:, 4]))}
    return out


def _proxy_image(job: dict) -> list:
    """Clean-module rows of one image: [(iou_mean, iou_consensus, iou_edge, cpx_mean, cpx_consensus, cpx_edge)]."""
    import cv2
    cv2.setNumThreads(1)
    mask = V.load_mask(job["split"], job["mod"], job["stem"])
    H, W = mask.shape
    nlab, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if nlab <= 1:
        return []
    comp_area = stats[:, cv2.CC_STAT_AREA].astype(np.float64)
    PM, fv = job["pm"], job["f_vote"]
    counts = []
    for q in PM:
        x0, y0 = max(int(math.floor(q[:, 0].min())), 0), max(int(math.floor(q[:, 1].min())), 0)
        x1, y1 = min(int(math.ceil(q[:, 0].max())) + 1, W), min(int(math.ceil(q[:, 1].max())) + 1, H)
        if x1 <= x0 or y1 <= y0:
            counts.append({})
            continue
        r = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(r, [np.round((q - [x0, y0]) * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
        ls = lab[y0:y1, x0:x1][r > 0]
        ls = ls[ls > 0]
        u, c = np.unique(ls, return_counts=True)
        counts.append(dict(zip(u.tolist(), c.tolist())))
    out = []
    for i, cnt in enumerate(counts):
        tot = sum(cnt.values())
        if not tot or fv[i] < 0.5:
            continue
        c, n = max(cnt.items(), key=lambda kv: kv[1])
        if n / tot < 0.95 or n / comp_area[c] < 0.9:
            continue
        if any(j != i and fv[j] >= 0.5 and counts[j].get(c, 0) / comp_area[c] > 0.03 for j in range(len(counts))):
            continue
        bx, by = stats[c, cv2.CC_STAT_LEFT], stats[c, cv2.CC_STAT_TOP]
        bw, bh = stats[c, cv2.CC_STAT_WIDTH], stats[c, cv2.CC_STAT_HEIGHT]
        ref = C.quad_from_mask(lab[by:by + bh, bx:bx + bw] == c)
        if ref is None:
            continue
        ref = ref + np.array([bx, by], dtype=np.float64)
        ms = [VC.corner_metrics(job[k][i], ref) for k in ("pm", "p", "er")]
        out.append(tuple(m["iou"] for m in ms) + tuple(m["corner_px"] for m in ms))
    return out


def clean_module_proxy(which: str, mod: str, view: str = "orig", df=None, workers: int | None = None) -> dict:
    """Label-free geometry proxy (section 6.3): candidates that alone cover one mask component are compared with
    `C.quad_from_mask(component)`. df: the candidates to judge (default: the written final table)."""
    if df is None:
        df = V.load_df(V.tbl(which, "candidates"))
    d = df[(df["mod"] == mod) & (df["view"] == view)]
    out = {"n_images": int(d["key"].nunique()), "n_candidates": int(len(d)), "n_clean": 0}
    if not len(d):
        return out
    jobs = []
    for key, g in d.groupby("key", sort=False):
        split, _, stem = C.parse_key(key)
        jobs.append({"split": split, "mod": mod, "stem": stem, "f_vote": g["f_vote"].to_numpy(np.float64),
                     "pm": np.stack([C.poly_from_json(x) for x in g["poly_mean"]]),
                     "p": np.stack([C.poly_from_json(x) for x in g["poly"]]),
                     "er": np.stack([C.poly_from_json(x) for x in g["poly_er"]]), "conf": g["f_vote"].to_numpy(np.float64)})
    res = [r for rr in _run_pool(_proxy_image, jobs, n_workers(workers)) for r in rr]
    A = SC._hulls(np.concatenate([j["p"] for j in jobs]))
    B = SC._hulls(np.concatenate([j["pm"] for j in jobs]))
    iou = SC.iou_pairs(A, B)
    out["iou_poly_vs_mean"] = {"p1": round_(np.percentile(iou, 1)), "p5": round_(np.percentile(iou, 5)),
                               "p50": round_(np.percentile(iou, 50))}
    out["trim_share"] = round_(float((d["n_trim"] > 0).mean()))
    out["n_clean"] = len(res)
    if res:
        a = np.asarray(res, dtype=np.float64)
        out["iou"] = {"mean": round_(a[:, 0].mean()), "consensus": round_(a[:, 1].mean()), "edge": round_(a[:, 2].mean())}
        out["corner_px"] = {"mean": round_(np.nanmean(a[:, 3]), 4), "consensus": round_(np.nanmean(a[:, 4]), 4),
                            "edge": round_(np.nanmean(a[:, 5]), 4)}
    return out


def decide_geometry(gain_consensus, oof_tab: dict, proxy: dict, cfg_corner: dict, edge_enabled: bool) -> dict:
    """geom_allowed / geom_src / warnings from the OOF study and the label-free proxy (section 6.3). Pure."""
    min_gain = float(cfg_corner["study"]["min_gain"])
    tol, p5_drop = float(cfg_corner["proxy_tol"]), float(cfg_corner["p5_drop_max"])
    po, pt = proxy.get("oof", {}), proxy.get("test", {})
    warnings, why = [], {}

    def mr(s):
        return (oof_tab.get(s) or {}).get("mean_r")

    def proxy_diff(p, s):
        i = p.get("iou")
        return None if not i else i[s] - i["mean"]

    a = gain_consensus is not None and gain_consensus >= min_gain
    dt = proxy_diff(pt, "consensus")
    b = dt is not None and dt >= -tol
    p5o, p5t = (po.get("iou_poly_vs_mean") or {}).get("p5"), (pt.get("iou_poly_vs_mean") or {}).get("p5")
    c = p5o is not None and p5t is not None and p5t >= p5o - p5_drop
    why["consensus"] = {"oof_gain": round_(gain_consensus, 6), "a_oof_gain": bool(a), "test_proxy_diff": round_(dt, 6),
                        "b_test_proxy": bool(b), "p5_oof": p5o, "p5_test": p5t, "c_p5": bool(c)}
    allowed = ["mean"]
    if a and b and c:
        allowed.append("consensus")
    ge = None if mr("edge") is None or mr("mean") is None else mr("edge") - mr("mean")
    de = proxy_diff(pt, "edge")
    ea, eb = ge is not None and ge >= min_gain, de is not None and de >= -tol
    why["edge"] = {"oof_gain": round_(ge, 6), "a_oof_gain": bool(ea), "test_proxy_diff": round_(de, 6),
                   "b_test_proxy": bool(eb), "enabled": bool(edge_enabled)}
    if "consensus" in allowed and edge_enabled and ea and eb:
        allowed.append("edge")
    if dt is None:
        warnings.append("proxy_empty: no clean module on test -> consensus / edge cannot be verified label-free")
    for name, g, dd in (("consensus", gain_consensus, dt), ("edge", ge, de)):
        if g is not None and dd is not None and abs(g) > 1e-9 and abs(dd) > 1e-9 and (g > 0) != (dd > 0):
            warnings.append(f"geom_direction_mismatch: {name} OOF mean r {g:+.5f} vs poly_mean but test proxy IoU "
                            f"{dd:+.5f} (OOF proxy {proxy_diff(po, name) if po.get('iou') else None})")
    src = max(allowed, key=lambda s: (mr(s) if mr(s) is not None else -1.0, -["mean", "consensus", "edge"].index(s)))
    return {"geom_allowed": allowed, "geom_src": src, "warnings": warnings, "decision": why}


def study(mod: str, workers: int, force: bool = False) -> dict:
    """Consensus parameter study of one modality -> CKPT/corner_refiner/consensus_{MOD}.json (round 2, OOF orig
    grid, then OOF + test tables with the chosen parameters and the label-free proxy). The two tables are kept as
    fuse parts, so the following fuse step does not recompute them."""
    path = VC.params_path(mod)
    base, edge = VC.default_params(), VC.edge_params()
    grid = study_grid(base)
    sig = hashlib.sha1(json.dumps({
        "v": VERSION, "oof": signature("oof", mod, 2, "orig", base, edge),
        "test": signature("test", mod, 2, "orig", base, edge), "grid": [VC.encode_params(p) for p in grid],
        "corner": {k: v for k, v in s2()["corner"].items() if k not in VC.CORNER_KEYS}}, sort_keys=True,
        default=str).encode()).hexdigest()
    if not force and path.exists() and V.read_json(path).get("signature") == sig:
        log(f"study {mod}: {path} is up to date -> reuse")
        return V.read_json(path)
    invalidate_stage_flag()
    cst = s2()["corner"]["study"]
    with V.timed(f"stage2v2/corner_study/{mod} grid"):
        jobs = build_jobs("oof", mod, 2, "orig", corner=base, edge=edge)
        for j in jobs:
            j["grid"] = grid
        res = _run_pool(_study_image, jobs, workers)
    agg = np.sum(res, axis=0) if res else np.zeros((len(grid) + 1, 3))
    n = int(agg[-1, 2])
    mean_r = [float(a[0] / a[2]) if a[2] else None for a in agg]
    cpx = [float(a[1] / a[2]) if a[2] else None for a in agg]
    best = 0
    if n:
        best = int(np.argmax([m for m in mean_r[:-1]]))
    replaced = bool(n and mean_r[best] - mean_r[0] >= float(cst["min_gain"]))
    chosen = grid[best] if replaced else grid[0]
    ci = best if replaced else 0
    log(f"study {mod}: n={n} mean r v1-mean {mean_r[-1]} default {mean_r[0]} best {mean_r[best]} "
        f"({VC.encode_params(grid[best])}) -> {'replace the defaults' if replaced else 'keep the defaults'}")
    dfo = fuse_table("oof", mod, 2, "orig", workers, chosen, edge)
    dft = fuse_table("test", mod, 2, "orig", workers, chosen, edge)
    oof_tab = geom_metrics(dfo, mod)
    proxy = {"oof": clean_module_proxy("oof", mod, df=dfo, workers=workers),
             "test": clean_module_proxy("test", mod, df=dft, workers=workers)}
    gain = None if not n else mean_r[ci] - mean_r[-1]
    dec = decide_geometry(gain, oof_tab, proxy, s2()["corner"], bool(edge.get("enable", True)))
    out = {"signature": sig, "mod": mod, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": V.SMOKE,
           "params": VC.encode_params(chosen), "defaults_replaced": replaced,
           "grid": [{"params": VC.encode_params(p), "mean_r": round_(mean_r[g], 6), "corner_px": round_(cpx[g], 4),
                     "default": g == 0} for g, p in enumerate(grid)],
           "mean_r_default": round_(mean_r[0], 6), "mean_r_best": round_(mean_r[ci], 6),
           "mean_r_v1_mean": round_(mean_r[-1], 6), "corner_px_default": round_(cpx[0], 4),
           "corner_px_best": round_(cpx[ci], 4), "corner_px_v1_mean": round_(cpx[-1], 4), "n": n,
           "oof_table": oof_tab, "proxy": proxy, "edge": edge,
           "eo_fallback": dfo.attrs["info"].get("fallback_share") if mod == "EO" else None, **dec}
    V.write_json(path, out)
    # the tables just built ARE what `fuse` would compute with these parameters: keep them as parts
    write_part(dfo, "oof", mod, 2, "orig", VC.load_params(mod), edge)
    write_part(dft, "test", mod, 2, "orig", VC.load_params(mod), edge)
    log(f"study {mod}: geom_allowed {dec['geom_allowed']} geom_src {dec['geom_src']} warnings {dec['warnings']} "
        f"-> {path}")
    return out


# ============================================================================ report
def _auc(y, s):
    """AUROC by average ranks (None when one class is absent)."""
    import pandas as pd
    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if not n1 or not n0:
        return None
    r = pd.Series(np.asarray(s, dtype=np.float64)).rank(method="average").to_numpy()
    return round(float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)), 4)


def det_ckpt_dir(round: int, branch: str, fold: int):
    """Section 6.2 `s2v2_detect.ckpt_dir`."""
    if round == 1:
        return V.CKPT / ("det_ir_puregray_r1" if branch == "obbg" else "det_ir_detrend_r1") / branch / f"fold{fold}"
    return V.CKPT / "det_ir_selftrain_r2" / branch / f"fold{fold}"


def _model_summaries() -> dict:
    out = {}
    keep = ("results", "val_per_class_best", "wall_sec", "epochs", "imgsz", "batch", "skipped", "reason", "mode",
            "init", "n_train", "n_val")
    for r in (1, 2):
        for b in V.BRANCHES:
            for f in V.run_folds():
                cd = det_ckpt_dir(r, b, f)
                ti, rc = cd / "train_info.json", cd / "results.csv"
                if ti.exists():
                    j = V.read_json(ti)
                    out[f"r{r}_{b}_f{f}"] = {k: j[k] for k in keep if k in j}
                elif rc.exists():
                    from stage2_detect import results_summary
                    out[f"r{r}_{b}_f{f}"] = {"results": results_summary(rc)}
    return out


def gt_recall(df, mod: str, view: str, keys: list) -> dict:
    """GT recall at IoU 0.5 per class of the candidates (`poly`) of one modality view, over `keys` (images
    without candidates count as misses), + the share of anomaly GT whose best candidate carries detector support."""
    import shapely
    gt = C.load_gt(mod)
    anom = C.ANOM[mod]
    d = df[(df["mod"] == mod) & (df["view"] == view)]
    groups = dict(tuple(d.groupby("key", sort=False)))
    det_cols = [c for c in (f"f_anom_{b}" for b in V.BRANCHES) if c in d.columns]
    acc = {}
    for key in keys:
        objs = gt.get(key, [])
        if not objs:
            continue
        best = np.zeros(len(objs))
        bdet = np.zeros(len(objs))
        g = groups.get(key)
        if g is not None and len(g):
            Gc = SC._hulls(np.stack([C.poly_from_json(p) for p in g["poly"]]))
            Gg = np.array([C.to_shapely(o["points"]) for o in objs], dtype=object)
            det = g[det_cols].to_numpy(np.float64).max(axis=1)
            ci, gi = shapely.STRtree(Gg).query(Gc, predicate="intersects")
            if len(ci):
                for a, b, x in zip(ci, gi, SC.iou_pairs(Gc[ci], Gg[gi])):
                    if x > best[b]:
                        best[b], bdet[b] = x, det[a]
        for o, x, dv in zip(objs, best, bdet):
            a = acc.setdefault(o["label"], [0, 0, 0.0, 0, 0])
            a[0] += 1
            a[1] += int(x >= 0.5)
            a[2] += float(x)
            a[3] += int(x >= 0.5 and dv >= 0.25)
            a[4] += int(x >= 0.75)
    out = {}
    for lab, a in acc.items():
        out[lab] = {"n_gt": a[0], "recall_iou50": round_(a[1] / a[0], 4), "recall_iou75": round_(a[4] / a[0], 4),
                    "mean_best_iou": round_(a[2] / a[0], 4)}
        if lab == anom:
            out[lab]["recall_iou50_det>=0.25"] = round_(a[3] / a[0], 4)
    return out


def _det(df) -> np.ndarray:
    return df[[f"f_anom_{b}" for b in V.BRANCHES]].to_numpy(np.float64).max(axis=1)


def _ir_table_stats(oof, test) -> dict:
    """Detector-level summary of one round's IR tables (OOF both views if present, test per domain)."""
    out = {"oof": {}, "test": {}}
    keys = image_keys("oof", "IR")
    for view in V.VIEWS:
        d = oof[(oof["mod"] == "IR") & (oof["view"] == view)]
        if not len(d):
            continue
        m = d[d["gt_iou"] >= 0.5]
        out["oof"][view] = {"domain": "IR_gray" if view == "orig" else "IR_pseudo", "n_images": len(keys),
                            "n_candidates": int(len(d)), "gt_recall": gt_recall(oof, "IR", view, keys),
                            "anomaly_auroc_on_matched": {"n": int(len(m)), "n_anom": int((m["gt_label"] == "hotspot").sum()),
                                                         "det_max": _auc(m["gt_label"] == "hotspot", _det(m)),
                                                         "f_max_anom": _auc(m["gt_label"] == "hotspot", m["f_max_anom"])},
                            "hotspot_cands_per_image": {"det>=0.25": round_(float((_det(d) >= 0.25).sum()) / len(keys), 3),
                                                        "det>=0.5": round_(float((_det(d) >= 0.5).sum()) / len(keys), 3)}}
    t = test[test["mod"] == "IR"]
    tkeys = image_keys("test", "IR")
    for dom in ("IR_gray", "IR_pseudo"):
        n_img = sum(V.domain_of(k) == dom for k in tkeys)
        d = t[t["domain"] == dom]
        if not n_img:
            continue
        dv = _det(d) if len(d) else np.zeros(0)
        per = d.assign(_h=dv >= 0.25).groupby("key")["_h"].sum() if len(d) else None
        out["test"][dom] = {"n_images": n_img, "n_candidates": int(len(d)),
                            "cands_per_image": round_(len(d) / n_img, 2),
                            "hotspot_cands_per_image": {"det>=0.25": round_(float((dv >= 0.25).sum()) / n_img, 3),
                                                        "det>=0.5": round_(float((dv >= 0.5).sum()) / n_img, 3)},
                            "images_with_hotspot_cand": int((per > 0).sum()) if per is not None else 0,
                            "n_heldout_rows": int(d["pl_heldout"].sum()) if len(d) else 0}
    return out


def stage_complete() -> list:
    """Missing outputs of a complete Stage 2 (empty list = complete)."""
    miss = []
    for r in (1, 2):
        for w in ("oof", "test"):
            for v in (("orig", "agc") if (r == 2 and w == "oof") else ("orig",)):
                for f in V.run_folds():
                    for b in V.BRANCHES:
                        p = raw_part_path(w, r, b, f, v)
                        if not p.exists():
                            miss.append(str(p))
    for w in ("oof", "test"):
        for r in (1, None):
            p = V.tbl(w, "candidates", r)
            if not p.exists():
                miss.append(str(p))
        for m, v in expected_parts(w, 2):
            if not part_path(w, m, 2, v).exists():
                miss.append(str(part_path(w, m, 2, v)))
    miss += [str(VC.params_path(m)) for m in C.MODS if not VC.params_path(m).exists()]
    miss += [str(V.PL_DIR / n) for n in ("pseudo_labels_ir.parquet", "images.parquet", "summary.json")
             if not (V.PL_DIR / n).exists()]
    return miss


def stale_outputs() -> list:
    """Candidate tables that exist but do not match their inputs any more (empty list = consistent): a part whose
    signature (raw-polygon parts, consensus parameters, held-out map, image list) changed after it was fused, or a
    merged table older than one of its parts (e.g. the study was redone after `fuse`). Only meaningful when
    `stage_complete()` is empty."""
    stale = []
    for r in (1, 2):
        for w in ("oof", "test"):
            for m, v in expected_parts(w, r):
                if part_path(w, m, r, v).exists() and not part_fresh(w, m, r, v):
                    stale.append(f"{part_path(w, m, r, v)} (stale part: re-run `--round {r} --steps fuse`)")
            out = V.tbl(w, "candidates", 1 if r == 1 else None)
            if out.exists() and not merged_fresh(w, r):
                stale.append(f"{out} (older than its parts: re-run `--round {r} --steps fuse`)")
    return stale


def report(round: int = 2) -> dict:
    """diagnostics/stage2_v2_report.json; writes STAGE_2.DONE (round 2, full run) when every output exists."""
    rep = {"meta": {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": V.SMOKE, "plan": str(V.V2),
                    "schedule": V.cfg().get("schedule"), "folds": V.run_folds(), **cand_cfg(),
                    "note": "IR: strict folds (honest). EO: inherited v1 folds (optimistic), geometry columns only "
                            "are new. The R1-vs-R2 OOF delta is an upper bound (section 12)."},
           "models": _model_summaries()}
    tabs = {}
    for name, r in (("r1", 1), ("final", None)):
        po, pt = V.tbl("oof", "candidates", r), V.tbl("test", "candidates", r)
        if po.exists() and pt.exists():
            tabs[name] = (V.load_df(po), V.load_df(pt))
    for name, (o, t) in tabs.items():
        rep[f"IR_{name}"] = _ir_table_stats(o, t)
    psumm = V.PL_DIR / "summary.json"
    ps = V.read_json(psumm) if psumm.exists() else None
    rep["pseudo_labels"] = ps
    if "r1" in tabs and "final" in tabs:
        a, b = rep["IR_r1"]["oof"].get("orig", {}), rep["IR_final"]["oof"].get("orig", {})
        rep["r1_vs_r2"] = {"r2_skipped": bool(ps and ps.get("r2_skip")),
                           "oof_orig_gt_recall": {"r1": a.get("gt_recall"), "r2": b.get("gt_recall")},
                           "oof_orig_anomaly_auroc": {"r1": a.get("anomaly_auroc_on_matched"),
                                                      "r2": b.get("anomaly_auroc_on_matched")},
                           "test_hotspot_cands_per_image": {"r1": {d: v["hotspot_cands_per_image"] for d, v in
                                                                   rep["IR_r1"]["test"].items()},
                                                            "r2": {d: v["hotspot_cands_per_image"] for d, v in
                                                                   rep["IR_final"]["test"].items()}}}
    rep["corner"] = {}
    for mod in C.MODS:
        p = VC.params_path(mod)
        R = {}
        if p.exists():
            j = V.read_json(p)
            R["study"] = {k: j.get(k) for k in ("params", "defaults_replaced", "mean_r_default", "mean_r_best",
                                                "mean_r_v1_mean", "corner_px_default", "corner_px_best",
                                                "corner_px_v1_mean", "n", "grid", "decision")}
            R["proxy"] = j.get("proxy")
            R["geom_allowed"], R["geom_src"], R["warnings"] = j.get("geom_allowed"), j.get("geom_src"), j.get("warnings")
        if "final" in tabs:
            o, t = tabs["final"]
            R["per_corner_oof"] = {v: geom_metrics(o, mod, v) for v in (V.VIEWS if mod == "IR" else ("orig",))}
            if mod == "EO":
                eo_o, eo_t = o[o["mod"] == "EO"], t[t["mod"] == "EO"]
                R["geom_fallback_image_share"] = {
                    w: round_(float(x.groupby("key")["geom_fallback"].any().mean()) if len(x) else 0.0)
                    for w, x in (("oof", eo_o), ("test", eo_t))}
                R["gt_recall_oof"] = gt_recall(o, "EO", "orig", image_keys("oof", "EO"))
        rep["corner"][mod] = R
    missing = stage_complete() if round == 2 else ["round 1 report: the stage is not complete"]
    if round == 2 and not missing:
        missing = stale_outputs()                           # everything exists: is it also consistent?
    rep["meta"]["stage_complete"] = not missing
    rep["meta"]["missing"] = missing[:20]
    V.write_json(REPORT, rep)
    log(f"report -> {REPORT}")
    if round == 2 and not V.SMOKE:
        if missing:
            raise SystemExit(f"[s2v2_candidates] FAIL: Stage 2 is incomplete, {STAGE}.DONE not written; "
                             f"{len(missing)} outputs missing or stale, e.g. {missing[:5]}")
        fin_o, fin_t = tabs["final"]
        V.mark_done(STAGE, {"oof_candidates": int(len(fin_o)), "test_candidates": int(len(fin_t)),
                            "geom_src": {m: rep["corner"][m].get("geom_src") for m in C.MODS},
                            "r2_skip": bool(ps and ps.get("r2_skip"))})
        log(f"{STAGE}.DONE written")
    return rep


# ============================================================================ selftest
def selftest(n_img: int = 120, workers: int = 8) -> bool:
    """EO re-fusion on `n_img` inherited v1 OOF images (CPU, nothing is written): the v1 candidates must be
    reproduced (geom_fallback share <= candidates.eo_fallback_max, poly_mean == v1 poly, same cand_ids); reports
    mean r of poly_mean vs poly vs poly_er against the GT."""
    import pandas as pd
    t0 = time.time()
    stems = sorted(C.stems("train"))
    stems = stems[::max(1, len(stems) // n_img)][:n_img]
    keys = [C.key_of("train", "EO", s) for s in stems]
    jobs = build_jobs("oof", "EO", 2, "orig", corner=VC.default_params(), keys=keys, with_gt=False)
    res = _run_pool(process_image, jobs, workers)
    df = typed_frame([r for rr in res for r in rr], "oof")
    v1 = pd.concat([j["v1"] for j in jobs], ignore_index=True)
    n_fb = int(df.groupby("key")["geom_fallback"].any().sum()) if len(df) else 0
    share = n_fb / max(len(jobs), 1)
    lim = float(s2()["candidates"]["eo_fallback_max"])
    same_ids = set(zip(df["key"], df["cand_id"])) == set(zip(v1["key"], v1["cand_id"].astype(int)))
    m = df.merge(v1[["key", "cand_id", "poly", "f_vote", "gt_iou"]], on=["key", "cand_id"], suffixes=("", "_v1"))
    verbatim = bool(len(m) == len(df) and (m["poly_mean"] == m["poly_v1"]).all()
                    and np.allclose(m["f_vote"], m["f_vote_v1"]) and np.allclose(m["gt_iou"], m["gt_iou_v1"]))
    gm = geom_metrics(df, "EO")
    ok = share <= lim and same_ids and verbatim and len(df) > 0
    log(f"selftest EO: {len(jobs)} images, {len(df)} candidates, geom_fallback images {n_fb} (share {share:.4f}, "
        f"limit {lim}), cand_ids == v1: {same_ids}, v1 columns verbatim: {verbatim}, consensus kept the v1 quad on "
        f"{int((df['poly'] == df['poly_mean']).sum())} rows, n_trim > 0 on {int((df['n_trim'] > 0).sum())}")
    log(f"selftest EO: OOF geometry vs GT (n={gm.get('n')}): " + ", ".join(
        f"{s} r={gm[s]['mean_r']} corner_px={gm[s]['corner_px']}" for s in ("mean", "consensus", "edge") if s in gm))
    log(f"selftest {'PASS' if ok else 'FAIL'} in {time.time() - t0:.1f}s")
    return bool(ok)


# ============================================================================ CLI
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--round", type=int, choices=(1, 2), default=2)
    ap.add_argument("--mods", default=None, help="EO,IR (default: round 1 -> IR, round 2 -> EO,IR)")
    ap.add_argument("--which", default="oof,test")
    ap.add_argument("--views", default=None, help="orig,agc (default: round 1 -> orig, round 2 -> orig,agc)")
    ap.add_argument("--steps", default=None, help="study,fuse,report (default: round 1 -> fuse; round 2 -> all)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="recompute parts / the study even when up to date")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    workers = n_workers(args.workers)
    if args.selftest:
        sys.exit(0 if selftest(workers=min(workers, 12)) else 1)
    rnd = args.round
    mods = D._parse_list(args.mods or ("IR" if rnd == 1 else "EO,IR"), C.MODS)
    which = D._parse_list(args.which, ("oof", "test"))
    views = D._parse_list(args.views or ("orig" if rnd == 1 else "orig,agc"), V.VIEWS)
    steps = D._parse_list(args.steps or ("fuse" if rnd == 1 else "study,fuse,report"), ("study", "fuse", "report"))
    if rnd == 1 and ("EO" in mods or "agc" in views or "study" in steps):
        raise SystemExit("[s2v2_candidates] round 1 is IR / view orig / fuse (+ report) only: EO candidates, the agc "
                         "view and the corner study belong to round 2")
    t0 = time.time()
    summary = {"round": rnd}
    if "study" in steps:
        for m in mods:
            j = study(m, workers, args.force)
            summary[f"study_{m}"] = {k: j.get(k) for k in ("geom_allowed", "geom_src", "mean_r_v1_mean",
                                                           "mean_r_best", "defaults_replaced", "warnings")}
    if "fuse" in steps:
        summary.update(step_fuse(rnd, mods, which, views, workers, args.force))
    if "report" in steps:
        rep = report(rnd)
        summary["stage_complete"] = rep["meta"]["stage_complete"]
    summary["runtime_sec"] = round(time.time() - t0, 1)
    print(json.dumps(summary, indent=1, default=str), flush=True)


if __name__ == "__main__":
    main()
