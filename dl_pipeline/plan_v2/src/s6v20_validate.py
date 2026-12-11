# -*- coding: utf-8 -*-
"""Step V20_validate: reproduce the numbers of docs/v20_hotspot/原理說明.md with s6v20_core and print an
"ours vs doc" table -> diagnostics/v20_validation.md + .json. CPU only, no training, nothing is fitted.

    python -B src/s6v20_validate.py [--workers N] [--no-extras] [--no-sensitivity]

(a) doc 8.4: train gray G01-G04 GT modules -> simulator (fg P1-P99 auto-level -> test palette -> JPEG 95) -> idx / w
    -> features; per-group / overall AUC of peak, wpeak, wpeak_k, mean(wpeak, wpeak_k) (= the rank mean inside W),
    v20 score; mean AP over the groups; worst-group AUC; cumulative precision / recall at the top 0.5 ... 10 %.
(b) doc 4 / 4.1 / 4.2 / 8.5: test pseudo-colour IR with the official-baseline boxes (= the doc's v6 boxes): replace
    procedure (top 850 + temporal adds), peak medians, top-1000 overlap of peak and mean(wpeak, wpeak_k), adjacent-
    frame consistency of the top ranks.
(c) doc 8.2 extras: adjacency on all train IR images (pairs, images with an adjacent frame, GT label consistency of
    corresponding modules) and on all 696 test IR images.
(d) sensitivity to the details the doc leaves open (mask vertex rounding, palette binning / sampling, argsort kind),
    on the official boxes (integer vertices) AND on paths.base (cliff_safe: float vertices, the boxes V20_select
    relabels).
The "ours vs doc" numbers of (a) use the doc's population (the 20,942 modules with a wpeak_k); (a) also evaluates the
mask vertex rounding (round / trunc) against the doc-8.4 numbers (the GT train boxes have float vertices). The doc-8.5
consistency is the per-pair rate over each image's OWN verified edges (K.adjacent_frames mode own).
Both readings of the wpeak_k neighbour rule are evaluated everywhere; the one closer to the doc is reported.
"""
from __future__ import annotations

import v2common as V  # noqa: E402  (must precede every v1 import, rule R2)

import argparse
import collections
import time
from pathlib import Path

import numpy as np
import pandas as pd

import s6v20_core as K

C = V.C
OUT_MD = V.DIAG / "v20_validation.md"
OUT_JSON = V.DIAG / "v20_validation.json"
FRACS = (0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.10)
TOPS = (300, 600, 1000, 1500)
SEARCHES = ("pseudo_only", "all_test")

DOC = {
    "sim": {"n_modules": 20942, "n_hot": 444,
            "peak_auc": {"overall": 0.909, "G01": 0.925, "G02": 0.982, "G03": 0.957, "G04": 0.757},
            "gpeak_auc_overall": 0.965,
            "combo": {"peak": {"mean_ap": 0.439, "worst_auc": 0.757, "top1.5": None},
                      "wpeak": {"mean_ap": 0.645, "worst_auc": 0.959, "top1.5": 0.62},
                      "mean_w": {"mean_ap": 0.656, "worst_auc": 0.824, "top1.5": 0.92}},
            "curve_prec": [1.00, 1.00, 0.92, 0.73, 0.53, 0.37, 0.20],
            "curve_rec": [0.23, 0.47, 0.65, 0.69, 0.75, 0.86, 0.95]},
    "test": {"n_pseudo": 200, "n_modules": 16364, "n_pairs": 288, "n_with_adj": 182, "n_sel": 850, "n_adds": 143,
             "n_hot_total": 993, "overlap_top1000": 321, "peak_med_other": 66, "peak_med_hot": 145,
             "consistency": {"peak": [0.58, 0.60, 0.61, 0.62], "wpeak": [0.49, 0.49, 0.49, 0.51],
                             "mean_w": [0.40, 0.48, 0.49, 0.49]}},
    "extras": {"train_pairs": 2165, "train_with_adj": 798, "n_train": 1046, "hot_consistent": [3002, 3016],
               "panel_consistent": [155201, 155215], "test_pairs": 1148, "test_with_adj": 578, "n_test": 696,
               "pseudo_gray_pairs": 0},
}


def log(msg: str) -> None:
    K.log(f"[validate] {msg}")


# ----------------------------------------------------------------------------- metrics
def _finite(s) -> np.ndarray:
    s = np.asarray(s, np.float64)
    lo = np.nanmin(np.where(np.isfinite(s), s, np.nan)) if np.isfinite(s).any() else 0.0
    return np.where(np.isfinite(s), s, lo - 1e6)


def auc(y, s) -> float | None:
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y, bool)
    if y.all() or not y.any():
        return None
    return float(roc_auc_score(y, _finite(s)))


def ap(y, s) -> float | None:
    from sklearn.metrics import average_precision_score
    y = np.asarray(y, bool)
    if not y.any():
        return None
    return float(average_precision_score(y, _finite(s)))


def curve(y, s, fracs=FRACS) -> dict:
    """Cumulative precision / recall of the top round(f * n) entries (stable order on ties)."""
    y = np.asarray(y, bool)
    order = np.argsort(-_finite(s), kind="stable")
    n, tot = len(y), max(int(y.sum()), 1)
    prec, rec, ks = [], [], []
    for f in fracs:
        k = max(1, int(round(f * n)))
        h = int(y[order[:k]].sum())
        ks.append(k)
        prec.append(h / k)
        rec.append(h / tot)
    return {"fracs": list(fracs), "k": ks, "precision": prec, "recall": rec}


def score_block(df: pd.DataFrame, col: str, groups: list) -> dict:
    y = df["hot"].to_numpy()
    out = {"overall_auc": auc(y, df[col]), "overall_ap": ap(y, df[col]), "group_auc": {}, "group_ap": {}}
    for g in groups:
        d = df[df["group"] == g]
        out["group_auc"][g] = auc(d["hot"], d[col])
        out["group_ap"][g] = ap(d["hot"], d[col])
    ga = [v for v in out["group_auc"].values() if v is not None]
    gp = [v for v in out["group_ap"].values() if v is not None]
    out["worst_auc"] = min(ga) if ga else None
    out["mean_ap"] = float(np.mean(gp)) if gp else None
    out["curve"] = curve(y, df[col])
    out["top1.5"] = out["curve"]["precision"][FRACS.index(0.015)]
    return out


# ----------------------------------------------------------------------------- (a) train simulation
def sim_frame(pal: np.ndarray, workers: int, c: dict | None = None) -> pd.DataFrame:
    c = c or K.cfg()
    grp = C.groups()
    gt = C.load_gt("IR")
    stems = [s for s in C.stems("train") if grp.get(s) in set(c["sim"]["groups"])]
    tasks, meta = [], {}
    for s in stems:
        k = C.key_of("train", "IR", s)
        objs = [o for o in gt[k] if o["label"] in K.LABELS_IR]
        tasks.append((k, [o["points"] for o in objs], pal, c))
        meta[k] = (grp[s], objs)
    res = dict(K.pmap(K._sim_feat_worker, tasks, workers, chunksize=4))
    rows = []
    for k, (g, objs) in meta.items():
        f = res[k]
        for i, o in enumerate(objs):
            r = {"key": k, "group": g, "obj": i, "hot": o["label"] == "hotspot", "n_pts": len(o["points"])}
            for col, arr in f.items():
                r[col] = arr[i]
            rows.append(r)
    return pd.DataFrame(rows)


def add_scores(df: pd.DataFrame, reading: str, kind) -> pd.DataFrame:
    d = df.copy()
    r = K.v20_rank(d["peak"].to_numpy(), d["wpeak"].to_numpy(), d[f"wpeak_k_{reading}"].to_numpy(), kind)
    d["wpeak_k"] = d[f"wpeak_k_{reading}"]
    d["mean_w"] = r["M"]
    d["v20"] = r["score"]
    return d


def doc_population(df: pd.DataFrame, reading: str) -> pd.DataFrame:
    """The doc-8.4 population (20,942 / 444): the simulated modules WITH a wpeak_k (scored, >= min_valid scored
    neighbours in their image); the ranks are recomputed on it by add_scores."""
    return df[np.isfinite(df[f"wpeak_k_{reading}"].to_numpy(np.float64))].reset_index(drop=True)


SIM_COLS = ("peak", "gpeak", "wpeak", "wpeak_k", "mean_w", "v20")


def sim_blocks(df: pd.DataFrame, reading: str, kind, groups: list) -> dict:
    d = add_scores(df, reading, kind)
    return {col: score_block(d, col, groups) for col in SIM_COLS}


def sim_dev(blk: dict) -> dict:
    """Absolute deviations of the doc-8.4 numbers (peak AUC overall + G01-G04, raw-gray peak AUC, mean AP / worst AUC /
    top-1.5 % of peak, wpeak, mean(wpeak, wpeak_k), its precision / recall curve); total = their sum."""
    d = DOC["sim"]
    dev = {"peak_auc": _dev(blk["peak"]["overall_auc"], d["peak_auc"]["overall"]),
           "gpeak_auc": _dev(blk["gpeak"]["overall_auc"], d["gpeak_auc_overall"])}
    for g in ("G01", "G02", "G03", "G04"):
        dev[f"peak_auc_{g}"] = _dev(blk["peak"]["group_auc"].get(g), d["peak_auc"][g])
    for col in ("peak", "wpeak", "mean_w"):
        dc = d["combo"][col]
        dev[f"{col}_mean_ap"] = _dev(blk[col]["mean_ap"], dc["mean_ap"])
        dev[f"{col}_worst_auc"] = _dev(blk[col]["worst_auc"], dc["worst_auc"])
        if dc["top1.5"] is not None:
            dev[f"{col}_top1.5"] = _dev(blk[col]["top1.5"], dc["top1.5"])
    for f, o, x in zip(FRACS, blk["mean_w"]["curve"]["precision"], d["curve_prec"]):
        dev[f"prec@{f}"] = _dev(o, x)
    for f, o, x in zip(FRACS, blk["mean_w"]["curve"]["recall"], d["curve_rec"]):
        dev[f"rec@{f}"] = _dev(o, x)
    return {"devs": dev, "total": float(sum(dev.values())), "max": float(max(dev.values()))}


def part_a(pal: np.ndarray, workers: int, kind, raster: bool = True) -> dict:
    t0 = time.time()
    c = K.cfg()
    df = sim_frame(pal, workers, c)
    V.save_df(df, K.CACHE / "feats_train_sim.parquet")
    groups = list(c["sim"]["groups"])
    unscored = ~np.isfinite(df["peak"].to_numpy())
    out = {"n_images": int(df["key"].nunique()), "n_modules": int(len(df)), "n_hot": int(df["hot"].sum()),
           "n_unscored": int(unscored.sum()), "n_hot_unscored": int((unscored & df["hot"].to_numpy()).sum()),
           "n_non4": int((df["n_pts"] != 4).sum()),
           "n_modules_scored": int((~unscored).sum()),
           "per_group": {g: {"modules": int((df["group"] == g).sum()),
                             "hot": int(df.loc[df["group"] == g, "hot"].sum())} for g in groups},
           "readings": {}}
    for rd in K.READINGS:
        d = add_scores(df, rd, kind)
        blk = {}                                         # full population (21,005; s6cnr_eval reproduces these)
        for col in SIM_COLS:
            blk[col] = score_block(d, col, groups)
        blk["n_wpeak_k_unscored"] = int((~np.isfinite(d["wpeak_k"].to_numpy())).sum())
        # variant: the rank mean computed inside each group (the doc's per-group tables might rank per group)
        dg = d.copy()
        for g in groups:
            m_ = (dg["group"] == g).to_numpy()
            dg.loc[m_, "mean_w"] = (K.pct(dg.loc[m_, "wpeak"].to_numpy(), kind)
                                    + K.pct(dg.loc[m_, "wpeak_k"].to_numpy(), kind)) / 2.0
        blk["mean_w_groupwise"] = score_block(dg, "mean_w", groups)
        # population restricted to the scored modules
        ds = add_scores(df[~unscored].reset_index(drop=True), rd, kind)
        blk["scored_only"] = {col: score_block(ds, col, groups) for col in ("peak", "wpeak", "mean_w", "v20")}
        # the doc's own population: modules with a wpeak_k (20,942 / 444) - the "ours vs doc" comparison uses it
        dp = doc_population(df, rd)
        blk["doc_pop"] = sim_blocks(dp, rd, kind, groups)
        blk["doc_pop_n"] = {"modules": int(len(dp)), "hot": int(dp["hot"].sum()),
                            "dropped": int(len(df) - len(dp)), "dropped_hot": int(df["hot"].sum() - dp["hot"].sum())}
        blk["doc_pop_dev"] = sim_dev(blk["doc_pop"])
        out["readings"][rd] = blk
    # mask rasterisation (doc 3.3 "用框的多邊形填滿成遮罩"): the train GT boxes have float vertices, so the doc-8.4
    # numbers tell the vertex rounding apart (the official test boxes are integer: (b) cannot)
    rd0 = c["neighbours"]["reading"]
    out["raster"] = {c["mask"]["vertex_round"]: {"dev": out["readings"][rd0]["doc_pop_dev"],
                                                 **_raster_summary(out["readings"][rd0]["doc_pop"]),
                                                 "n_doc_pop": out["readings"][rd0]["doc_pop_n"]["modules"]}}
    if raster:
        for mode in ("round", "trunc"):
            if mode in out["raster"]:
                continue
            ca = V.deep_merge(c, {"mask": {"vertex_round": mode}})
            dfa = sim_frame(pal, workers, ca)
            ba = sim_blocks(doc_population(dfa, rd0), rd0, kind, groups)
            out["raster"][mode] = {"dev": sim_dev(ba), **_raster_summary(ba),
                                   "n_doc_pop": int(np.isfinite(dfa[f"wpeak_k_{rd0}"].to_numpy(np.float64)).sum())}
    out["raster_best"] = min(out["raster"], key=lambda m: out["raster"][m]["dev"]["total"])
    out["sec"] = round(time.time() - t0, 1)
    log(f"(a) train simulation: {out['n_modules']} modules / {out['n_hot']} hotspots on {out['n_images']} images "
        f"(unscored {out['n_unscored']}; doc population {out['readings'][rd0]['doc_pop_n']}); vertex rounding: " +
        ", ".join(f"{m} dev {v['dev']['total']:.4f}" for m, v in out["raster"].items()) +
        f" -> closest {out['raster_best']} [{out['sec']}s]")
    if out["raster_best"] != c["mask"]["vertex_round"]:
        log(f"WARN mask.vertex_round={c['mask']['vertex_round']} but {out['raster_best']} reproduces doc 8.4 better")
    return out


def _raster_summary(blk: dict) -> dict:
    return {"peak_auc": blk["peak"]["overall_auc"], "gpeak_auc": blk["gpeak"]["overall_auc"],
            "peak_group_auc": blk["peak"]["group_auc"], "wpeak_mean_ap": blk["wpeak"]["mean_ap"],
            "mean_w_mean_ap": blk["mean_w"]["mean_ap"], "mean_w_top1.5": blk["mean_w"]["top1.5"]}


# ----------------------------------------------------------------------------- (b) test with official boxes
def mods_index(mods: dict) -> tuple:
    polys = {k: [m[1] for m in ms] for k, ms in mods.items()}
    row = {}
    n = 0
    for k, ms in mods.items():
        for i in range(len(ms)):
            row[(k, i)] = n
            n += 1
    return polys, row


def consistency(sel: np.ndarray, corr: list, row: dict) -> dict:
    """Of the (selected module, adjacent frame) correspondences: share whose counterpart is selected too (pair_rate),
    and per selected module with >= 1 counterpart: share with any selected counterpart (module_any_rate) / mean share
    (module_mean_rate). With the correspondences of the OWN-edge adjacency (K.adjacent_frames mode own) pair_rate is
    the doc-8.5 statistic."""
    tot = hit = 0
    per_mod = collections.defaultdict(list)
    for k, i, kb, j, _ in corr:
        a = row[(k, i)]
        if not sel[a]:
            continue
        b = bool(sel[row[(kb, j)]])
        tot += 1
        hit += b
        per_mod[a].append(b)
    return {"pairs": tot, "pair_rate": hit / tot if tot else None,
            "modules": len(per_mod), "module_any_rate": (float(np.mean([any(v) for v in per_mod.values()]))
                                                         if per_mod else None),
            "module_mean_rate": (float(np.mean([np.mean(v) for v in per_mod.values()])) if per_mod else None)}


def topk_mask(s, k: int) -> np.ndarray:
    return K.top_n(_finite(s), k)


def run_test(mods: dict, labels0: list, pal: np.ndarray, adjfs: dict, c: dict, workers: int, kind,
             corrs: dict | None = None, corrs_own: dict | None = None) -> tuple:
    """Features + both readings' replace procedure on the given pseudo-colour modules; temporal adds and adjacent-
    frame consistency for every adjacency search in `adjfs` (search -> adjacent_frames(), the symmetric vote
    adjacency); `corrs_own` (search -> correspondences of the own-edge adjacency) adds the doc-8.5 statistic."""
    df = K.features_frame(mods, pal, workers, c)
    polys, row = mods_index(mods)
    iou_same = float(c["temporal"]["iou_same"])
    if corrs is None:
        corrs = {s_: K.correspondences(polys, a_, iou_same) for s_, a_ in adjfs.items()}
    corrs_own = corrs_own or {}
    n_sel = int(c["select"]["n"])
    hot0 = np.array([lab == "hotspot" for lab in labels0], bool)
    peak = df["peak"].to_numpy()
    out = {"n_modules": int(len(df)), "n_unscored": int((~np.isfinite(peak)).sum()),
           "peak_med_hot": float(np.nanmedian(peak[hot0])) if hot0.any() else None,
           "peak_med_other": float(np.nanmedian(peak[~hot0])),
           "n_hot_input": int(hot0.sum()), "readings": {}}
    for rd in K.READINGS:
        r = K.v20_rank(peak, df["wpeak"].to_numpy(), df[f"wpeak_k_{rd}"].to_numpy(), kind)
        sel = K.top_n(r["score"], n_sel)
        labels = {}
        for k, ms in mods.items():
            labels[k] = K.relabel([m[2] for m in ms], [bool(sel[row[(k, i)]]) for i in range(len(ms))], "replace")
        add_sets = {s_: K.temporal_adds(polys, labels, a_, iou_same) for s_, a_ in adjfs.items()}
        adds = {s_: len(v_) for s_, v_ in add_sets.items()}
        s0 = c["temporal"]["search"]
        final = {a for (k, i), a in row.items() if sel[a]} | {row[ki] for ki in add_sets.get(s0, {})}
        top_peak = topk_mask(peak, 1000)
        top_m = topk_mask(r["M"], 1000)
        scores = (("peak", peak), ("wpeak", df["wpeak"].to_numpy()), ("mean_w", r["M"]), ("v20", r["score"]))
        cons = {s_: {name: {str(t): consistency(topk_mask(sc, t), corr, row) for t in TOPS} for name, sc in scores}
                for s_, corr in corrs.items()}
        cons_own = {s_: {name: {str(t): consistency(topk_mask(sc, t), corr, row) for t in TOPS} for name, sc in scores}
                    for s_, corr in corrs_own.items()}
        blk = {"n_sel": int(sel.sum()), "n_adds": adds, "n_hot_total": {s_: int(sel.sum()) + v for s_, v in adds.items()},
               "overlap_top1000_peak_mean_w": int((top_peak & top_m).sum()),
               "input_hot_in_sel": int((sel & hot0).sum()), "input_panel_to_hot": int((sel & ~hot0).sum()),
               "input_hot_to_panel": int((~sel & hot0).sum()),
               "sel_from_A": int((sel & (r["A"] >= r["W"])).sum()), "sel_from_W": int((sel & (r["W"] > r["A"])).sum()),
               "n_wpeak_k_unscored": int((~np.isfinite(df[f"wpeak_k_{rd}"].to_numpy())).sum()),
               "consistency": cons, "consistency_own": cons_own,
               "sel_keys": sorted(f"{k}#{i}" for (k, i), a in row.items() if sel[a]),
               "final_keys": sorted(f"{k}#{i}" for (k, i), a in row.items() if a in final)}
        out["readings"][rd] = blk
    out["n_correspondences"] = {s_: len(v) for s_, v in corrs.items()}
    out["n_correspondences_own"] = {s_: len(v) for s_, v in corrs_own.items()}
    return out, df, corrs


def part_b(pal: np.ndarray, workers: int, kind) -> tuple:
    t0 = time.time()
    c = K.cfg()
    pseudo = K.pseudo_test_keys()
    off, _, _ = K.load_submission(K.resolve(c["paths"]["official"]))
    mods = K.pseudo_modules(off, pseudo)
    labels0 = [m[2] for ms in mods.values() for m in ms]
    adjs = {s_: K.load_adjacency(s_) for s_ in SEARCHES}
    adjfs = {s_: K.adjacent_frames(a_) for s_, a_ in adjs.items()}
    corrs, corrs_own = test_correspondences(mods, adjs, c)
    res, df, corrs = run_test(mods, labels0, pal, adjfs, c, workers, kind, corrs, corrs_own)
    V.save_df(df, K.CACHE / "feats_test_official.parquet")
    res.update({"n_pseudo": len(pseudo), "sec": round(time.time() - t0, 1),
                "adjacency": {s_: {"n_pairs": a_["n_pairs"], "n_with_adj": a_["n_images_with_adjacent"],
                                   "n_directed_ok": sum(e["ok"] for e in a_["edges"]),
                                   "search_all": a_.get("search_all")} for s_, a_ in adjs.items()}})
    log(f"(b) official boxes: {res['n_modules']} modules; adds " +
        ", ".join(f"{rd}/{s_} +{res['readings'][rd]['n_adds'][s_]}" for rd in K.READINGS for s_ in SEARCHES)
        + f" [{res['sec']}s]")
    return res, (mods, labels0, adjfs, corrs, corrs_own)


def test_correspondences(mods: dict, adjs: dict, c: dict) -> tuple:
    """(sym, own) correspondences per adjacency search of the given modules (the boxes only: shared by every variant
    of (d))."""
    polys, _ = mods_index(mods)
    iou_same = float(c["temporal"]["iou_same"])
    sym = {s_: K.correspondences(polys, K.adjacent_frames(a_, "sym"), iou_same) for s_, a_ in adjs.items()}
    own = {s_: K.correspondences(polys, K.adjacent_frames(a_, "own"), iou_same) for s_, a_ in adjs.items()}
    return sym, own


# ----------------------------------------------------------------------------- (c) adjacency extras
def part_c(workers: int) -> dict:
    t0 = time.time()
    c = K.cfg()
    p = c["temporal"]
    out = {}
    gt = C.load_gt("IR")
    tkeys = [C.key_of("train", "IR", s) for s in C.stems("train")]
    adj = K.build_adjacency(tkeys, workers, p)
    adjf = K.adjacent_frames(adj)
    polys = {k: [o["points"] for o in gt[k] if o["label"] in K.LABELS_IR] for k in tkeys}
    labs = {k: [o["label"] for o in gt[k] if o["label"] in K.LABELS_IR] for k in tkeys}
    cnt = collections.Counter()
    for k, i, kb, j, _ in K.correspondences(polys, adjf, float(p["iou_same"])):
        a, b = labs[k][i], labs[kb][j]
        cnt[(a, b == a)] += 1
    out["train"] = {"n_images": len(tkeys), "n_pairs": adj["n_pairs"], "n_with_adj": adj["n_images_with_adjacent"],
                    "hot_consistent": [cnt[("hotspot", True)], cnt[("hotspot", True)] + cnt[("hotspot", False)]],
                    "panel_consistent": [cnt[("solar_panel", True)],
                                         cnt[("solar_panel", True)] + cnt[("solar_panel", False)]]}
    at = K.load_adjacency("all_test")
    sa = at["search_all"]
    out["test_all"] = {"n_images": sa["n_images"], "n_pairs": sa["n_pairs"], "n_with_adj": sa["n_images_with_adjacent"],
                       "pair_kinds": sa["pair_kinds"], "pseudo_pairs": at["n_pairs"],
                       "pseudo_with_adj": at["n_images_with_adjacent"]}
    out["sec"] = round(time.time() - t0, 1)
    log(f"(c) train pairs {out['train']['n_pairs']} ({out['train']['n_with_adj']} images), test pairs "
        f"{out['test_all']['n_pairs']} ({out['test_all']['n_with_adj']} images) [{out['sec']}s]")
    return out


# ----------------------------------------------------------------------------- (d) sensitivity
def sens_variants(base: dict) -> dict:
    """The details the doc leaves open, each flipped against the configured value."""
    return {
        "vertex_round=" + ("trunc" if base["mask"]["vertex_round"] == "round" else "round"):
            {"mask": {"vertex_round": "trunc" if base["mask"]["vertex_round"] == "round" else "round"}},
        "palette.binning=" + ("quantile_edges" if base["palette"]["binning"] == "equal_count" else "equal_count"):
            {"palette": {"binning": "quantile_edges" if base["palette"]["binning"] == "equal_count" else "equal_count"}},
        "palette.sampling=" + ("per_image_rng" if base["palette"]["sampling"] == "global_rng" else "global_rng"):
            {"palette": {"sampling": "per_image_rng" if base["palette"]["sampling"] == "global_rng" else "global_rng"}},
        "argsort_kind=" + ("stable" if base["select"].get("argsort_kind") in (None, "", "quicksort") else "quicksort"):
            {"select": {"argsort_kind": "stable" if base["select"].get("argsort_kind") in (None, "", "quicksort")
                        else "quicksort"}},
    }


def part_d(ctx: tuple, b_res: dict, workers: int, kind) -> dict:
    """Sensitivity of the selection to the open details on BOTH box sets: the official boxes of (b) (integer vertices,
    = the doc's v6 boxes) and paths.base (the boxes V20_select actually relabels; cliff_safe has float vertices, so
    the vertex rounding matters there). Counts: modules swapped in the top 850 and in the final replace set (top 850
    + temporal adds of temporal.search)."""
    c0 = K.cfg()
    s0 = c0["temporal"]["search"]
    pseudo = K.pseudo_test_keys()
    variants = sens_variants(c0)
    pal0 = K.load_palette()
    pals = {name: K.build_palette(pseudo, V.deep_merge(c0, over)["palette"])["pal"]
            for name, over in variants.items() if "palette" in over}
    mods, labels0, adjfs, corrs = ctx[:4]
    sets = {"official": (str(K.resolve(c0["paths"]["official"])), mods, labels0, corrs, b_res)}
    bpath = K.resolve(c0["paths"]["base"])
    bsub, _, _ = K.load_submission(bpath)
    mods_b = K.pseudo_modules(bsub, [k for k in bsub if k in set(pseudo)])         # V20_select's module order
    labels_b = [m[2] for ms in mods_b.values() for m in ms]
    t0 = time.time()
    res_b, _, corrs_b = run_test(mods_b, labels_b, pal0, adjfs, c0, workers, kind)
    log(f"(d) base {bpath.name}: default run {res_b['n_modules']} modules [{time.time() - t0:.0f}s]")
    sets["base"] = (str(bpath), mods_b, labels_b, corrs_b, res_b)
    out = {}
    for sname, (path, m_, l_, co_, dres) in sets.items():
        blk = {"path": path, "n_modules": dres["n_modules"], "n_unscored": dres["n_unscored"],
               "n_hot_input": dres["n_hot_input"],
               "default": {rd: {"n_adds": dres["readings"][rd]["n_adds"],
                                "input_hot_in_sel": dres["readings"][rd]["input_hot_in_sel"],
                                "n_final": len(dres["readings"][rd]["final_keys"])} for rd in K.READINGS},
               "variants": {}}
        for name, over in variants.items():
            t0 = time.time()
            c = V.deep_merge(c0, over)
            kd = c["select"].get("argsort_kind") if "select" in over else kind
            res, _, _ = run_test(m_, l_, pals.get(name, pal0), adjfs, c, workers, kd, corrs=co_)
            v = {"n_unscored": res["n_unscored"], "peak_med_other": res["peak_med_other"]}
            for rd in K.READINGS:
                a, d = res["readings"][rd], dres["readings"][rd]
                v[rd] = {"n_adds": a["n_adds"], "overlap_top1000_peak_mean_w": a["overlap_top1000_peak_mean_w"],
                         "input_hot_in_sel": a["input_hot_in_sel"],
                         "top850_swapped": len(set(a["sel_keys"]) - set(d["sel_keys"])),
                         "final_swapped": len(set(a["final_keys"]) ^ set(d["final_keys"])),
                         "n_final": len(a["final_keys"])}
            blk["variants"][name] = v
            log(f"(d) {sname} {name}: " + ", ".join(
                f"{rd} top-850 swapped {v[rd]['top850_swapped']}, final ({s0}) sym. diff {v[rd]['final_swapped']}"
                for rd in K.READINGS) + f" [{time.time() - t0:.0f}s]")
        out[sname] = blk
    return out


# ----------------------------------------------------------------------------- verdict / report
def _dev(ours, doc) -> float:
    if ours is None or doc is None:
        return 0.0
    return abs(float(ours) - float(doc))


def own_cons(rb: dict, s_: str, col: str):
    """The doc-8.5 statistic (own-edge pair rate) at TOPS, None when not computed."""
    co = rb.get("consistency_own", {}).get(s_)
    return [co[col][str(t)]["pair_rate"] for t in TOPS] if co else [None] * len(TOPS)


def verdict(a: dict, b: dict) -> dict:
    """Per neighbour reading: deviation from the doc on the quantities that depend on wpeak_k (doc-8.4 population;
    adds and the doc-8.5 consistency with the configured adjacency search). Per adjacency search: deviation on the
    adjacency numbers, the temporal adds and the doc-8.5 peak consistency of the kept reading. Vertex rounding: (a)."""
    d = DOC
    s0 = K.cfg()["temporal"]["search"]
    out = {}
    for rd in K.READINGS:
        ra, rb = a["readings"][rd], b["readings"][rd]
        m = ra.get("doc_pop", ra)["mean_w"]
        devs = {
            "test_adds": _dev(rb["n_adds"][s0], d["test"]["n_adds"]) / max(d["test"]["n_adds"], 1),
            "test_overlap": _dev(rb["overlap_top1000_peak_mean_w"], d["test"]["overlap_top1000"]) / 321.0,
            "sim_mean_ap": _dev(m["mean_ap"], d["sim"]["combo"]["mean_w"]["mean_ap"]),
            "sim_worst_auc": _dev(m["worst_auc"], d["sim"]["combo"]["mean_w"]["worst_auc"]),
            "sim_top1.5": _dev(m["top1.5"], d["sim"]["combo"]["mean_w"]["top1.5"]),
            "sim_curve": float(np.mean([_dev(o, x) for o, x in zip(m["curve"]["precision"], d["sim"]["curve_prec"])])),
            "test_consistency_mean_w": float(np.mean([
                _dev(o, x) for o, x in zip(own_cons(rb, s0, "mean_w"), d["test"]["consistency"]["mean_w"])])),
        }
        out[rd] = {"devs": devs, "total": float(sum(devs.values()))}
    ta, tb = out[K.READINGS[0]]["total"], out[K.READINGS[1]]["total"]
    same = abs(ta - tb) < 1e-3                           # indistinguishable: keep the configured reading
    best = K.cfg()["neighbours"]["reading"] if same else (K.READINGS[0] if ta <= tb else K.READINGS[1])
    out["best"] = best
    out["identical"] = same
    srch = {}
    for s_ in SEARCHES:
        ad = b["adjacency"][s_]
        rb = b["readings"][best]
        srch[s_] = {"pairs": _dev(ad["n_pairs"], d["test"]["n_pairs"]) / d["test"]["n_pairs"],
                    "images": _dev(ad["n_with_adj"], d["test"]["n_with_adj"]) / d["test"]["n_with_adj"],
                    "adds": _dev(rb["n_adds"][s_], d["test"]["n_adds"]) / d["test"]["n_adds"],
                    "consistency_peak": float(np.mean([_dev(o, x) for o, x in zip(own_cons(rb, s_, "peak"),
                                                                                  d["test"]["consistency"]["peak"])]))}
        srch[s_]["total"] = float(sum(srch[s_].values()))
    out["search"] = srch
    out["best_search"] = min(SEARCHES, key=lambda s_: srch[s_]["total"])
    if a.get("raster"):
        out["vertex_round"] = {m_: v_["dev"]["total"] for m_, v_ in a["raster"].items()}
        out["best_vertex_round"] = a["raster_best"]
    return out


def f3(x, nd=3) -> str:
    if x is None:
        return "-"
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}"
    return f"{float(x):.{nd}f}"


def fl(xs, nd=2) -> str:
    return " / ".join(f3(x, nd) for x in xs)


def render_md(res: dict) -> str:
    d, a, b = DOC, res["a"], res["b"]
    R = K.READINGS
    G4 = ("G01", "G02", "G03", "G04")
    cfg_ = res["config"]
    s0 = cfg_["temporal"]["search"]
    hdr = f"| item | doc | ours `{R[0]}` | ours `{R[1]}` |\n|---|---|---|---|"
    L = [f"# v20 validation: ours vs doc\n",
         f"Generated by `src/s6v20_validate.py` on {res['time']} (CPU, no training). Doc: "
         f"`docs/v20_hotspot/原理說明.md`. Config: `configs/v20.yaml` (reading default `{res['config_reading']}`, "
         f"mask vertex rounding `{cfg_['mask']['vertex_round']}`, palette binning "
         f"`{cfg_['palette']['binning']}`, sampling `{cfg_['palette']['sampling']}`, argsort "
         f"`{cfg_['select']['argsort_kind']}`, adjacency search `{s0}`, reasons `{cfg_['reasons'].get('mode', 'doc')}`"
         f").\n",
         f"Pseudo-colour test IR (doc 2.1): {res['prep']['n_pseudo']} of {res['prep']['n_test_ir']} "
         f"(identical to v1 ir_palette_info: {res['prep']['pseudo_equals_v1']}). Palette: "
         f"{res['prep']['n_samples']:,} sampled px; pal[0] {res['prep']['pal0']}, pal[255] {res['prep']['pal255']}.\n",
         "## (a) Train simulation, doc 8.4 (G01-G04 GT modules, gray -> P1-P99 -> palette -> JPEG 95)\n"]
    ra = [a["readings"][r] for r in R]
    rp = [x["doc_pop"] for x in ra]
    pn = ra[0]["doc_pop_n"]
    L += [f"Population = the doc's: the modules WITH a wpeak_k ({pn['modules']:,} / {pn['hot']} of all {a['n_modules']:,}"
          f" / {a['n_hot']} G01-G04 GT modules: {pn['dropped']} dropped, {pn['dropped_hot']} of them hotspots, "
          f"{a['n_unscored']} unscored (< 30 px), non-4-point polygons {a['n_non4']}); pct ranks recomputed on it.\n",
          hdr,
          f"| modules / hotspots | {d['sim']['n_modules']:,} / {d['sim']['n_hot']} | " +
          " | ".join(f"{x['doc_pop_n']['modules']:,} / {x['doc_pop_n']['hot']}" for x in ra) + " |",
          f"| peak AUC overall (sim) | {d['sim']['peak_auc']['overall']} | " +
          " | ".join(f3(x["peak"]["overall_auc"]) for x in rp) + " |",
          f"| peak AUC G01 / G02 / G03 / G04 | {fl([d['sim']['peak_auc'][g] for g in G4], 3)} | " +
          " | ".join(fl([x["peak"]["group_auc"][g] for g in G4], 3) for x in rp) + " |",
          f"| peak AUC raw gray (no simulation) | {d['sim']['gpeak_auc_overall']} | " +
          " | ".join(f3(x["gpeak"]["overall_auc"]) for x in rp) + " |"]
    for col, name in (("peak", "peak"), ("wpeak", "wpeak"), ("mean_w", "mean(wpeak, wpeak_k)")):
        dc = d["sim"]["combo"][col]
        L.append(f"| {name}: mean AP / worst-group AUC / top-1.5 % precision | "
                 f"{f3(dc['mean_ap'])} / {f3(dc['worst_auc'])} / {f3(dc['top1.5'], 2)} | " +
                 " | ".join(f"{f3(x[col]['mean_ap'])} / {f3(x[col]['worst_auc'])} / {f3(x[col]['top1.5'], 2)}"
                            for x in rp) + " |")
    L += [f"| mean(wpeak, wpeak_k) cum. precision @0.5/1/1.5/2/3/5/10 % | {fl(d['sim']['curve_prec'])} | " +
          " | ".join(fl(x["mean_w"]["curve"]["precision"]) for x in rp) + " |",
          f"| mean(wpeak, wpeak_k) recall @0.5/1/1.5/2/3/5/10 % | {fl(d['sim']['curve_rec'])} | " +
          " | ".join(fl(x["mean_w"]["curve"]["recall"]) for x in rp) + " |",
          f"| wpeak_k alone: G01 AUC (doc's worst mean(wpeak, wpeak_k) AUC is 0.824) | - | " +
          " | ".join(f3(x["wpeak_k"]["group_auc"]["G01"]) for x in rp) + " |",
          f"| sum of abs. deviations from the 8.4 numbers above | 0 | " +
          " | ".join(f"{x['doc_pop_dev']['total']:.3f} (max {x['doc_pop_dev']['max']:.3f})" for x in ra) + " |",
          f"| all {a['n_modules']:,} modules: peak AUC / wpeak worst AUC / mean(wpeak, wpeak_k) AP / worst / "
          f"top-1.5 % | - | " +
          " | ".join(f"{f3(x['peak']['overall_auc'])} / {f3(x['wpeak']['worst_auc'])} / {f3(x['mean_w']['mean_ap'])} / "
                     f"{f3(x['mean_w']['worst_auc'])} / {f3(x['mean_w']['top1.5'], 2)}" for x in ra) + " |",
          f"| mean(wpeak, wpeak_k) ranked per group (all modules): mean AP / worst AUC / G01 AUC | - | " +
          " | ".join(f"{f3(x['mean_w_groupwise']['mean_ap'])} / {f3(x['mean_w_groupwise']['worst_auc'])} / "
                     f"{f3(x['mean_w_groupwise']['group_auc']['G01'])}" for x in ra) + " |"]
    if a.get("raster"):
        L += ["\nMask rasterisation (doc 3.3 \"用框的多邊形填滿成遮罩\"; float vertices -> int32 for cv2.fillPoly). The train GT "
              "boxes mostly have float vertices, the official test boxes integer ones, so only (a) tells the readings "
              f"apart (reading `{res['config_reading']}`, doc population):\n",
              "| vertex_round | modules | peak AUC (G01/G02/G03/G04) | raw-gray peak AUC | wpeak AP | "
              "mean(wpeak, wpeak_k) AP / top-1.5 % | sum of abs. deviations |\n|---|---|---|---|---|---|---|"]
        for m_, v_ in a["raster"].items():
            L.append(f"| {m_}{' (config)' if m_ == cfg_['mask']['vertex_round'] else ''} | {f3(v_.get('n_doc_pop'))} | "
                     f"{f3(v_['peak_auc'])} ({fl([v_['peak_group_auc'][g] for g in G4], 3)}) | "
                     f"{f3(v_['gpeak_auc'])} | {f3(v_['wpeak_mean_ap'])} | {f3(v_['mean_w_mean_ap'])} / "
                     f"{f3(v_['mean_w_top1.5'], 2)} | {v_['dev']['total']:.3f} |")
        L.append(f"\nClosest to the doc: `{a['raster_best']}`.\n")
    L.append("\nPer-group AUC (ours, doc population; overall = pooled G01-G04):\n")
    L.append("| score | reading | G01 | G02 | G03 | G04 | overall | mean AP | worst |\n|---|---|---|---|---|---|---|---|---|")
    for col in SIM_COLS:
        for r in R:
            x = a["readings"][r]["doc_pop"][col]
            if col in ("peak", "gpeak", "wpeak") and r != R[0]:
                continue
            L.append(f"| {col} | {r if col in ('wpeak_k', 'mean_w', 'v20') else 'n/a'} | " +
                     " | ".join(f3(x["group_auc"][g]) for g in G4) +
                     f" | {f3(x['overall_auc'])} | {f3(x['mean_ap'])} | {f3(x['worst_auc'])} |")
    rb = [b["readings"][r] for r in R]
    L += ["\n## (b) Test pseudo-colour IR, official-baseline boxes (= doc v6 boxes), replace procedure\n", hdr,
          f"| pseudo-colour images | {d['test']['n_pseudo']} | {b['n_pseudo']} | same |",
          f"| modules (unscored) | {d['test']['n_modules']:,} | {b['n_modules']:,} ({b['n_unscored']}) | same |",
          *[f"| adjacency `{s_}`: pairs / images with an adjacent frame | {d['test']['n_pairs']} / "
            f"{d['test']['n_with_adj']} | {b['adjacency'][s_]['n_pairs']} / {b['adjacency'][s_]['n_with_adj']} | same |"
            for s_ in SEARCHES],
          f"| 4.1 selected | {d['test']['n_sel']} | " + " | ".join(str(x["n_sel"]) for x in rb) + " |",
          *[f"| 4.2 temporal adds, adjacency `{s_}` | +{d['test']['n_adds']} | " +
            " | ".join(f"+{x['n_adds'][s_]}" for x in rb) + " |" for s_ in SEARCHES],
          *[f"| pseudo-colour hotspots, adjacency `{s_}` | {d['test']['n_hot_total']} | " +
            " | ".join(str(x["n_hot_total"][s_]) for x in rb) + " |" for s_ in SEARCHES],
          f"| top-1000 overlap peak vs mean(wpeak, wpeak_k) | {d['test']['overlap_top1000']} | " +
          " | ".join(str(x["overlap_top1000_peak_mean_w"]) for x in rb) + " |",
          f"| peak median: other modules | {d['test']['peak_med_other']} | {f3(b['peak_med_other'], 1)} | same |",
          f"| peak median: hotspot modules (doc: v6's 198; ours: official's {b['n_hot_input']}) | "
          f"{d['test']['peak_med_hot']} | {f3(b['peak_med_hot'], 1)} | same |",
          f"| official hotspots kept in top 850 (doc: v6 kept 114 of 198) | - | " +
          " | ".join(str(x["input_hot_in_sel"]) for x in rb) + " |",
          f"| selected via A (peak) / via W | - | " + " | ".join(f"{x['sel_from_A']} / {x['sel_from_W']}" for x in rb)
          + " |"]
    for s_ in SEARCHES:
        for col, name in (("peak", "peak"), ("wpeak", "wpeak"), ("mean_w", "mean(wpeak, wpeak_k)")):
            L.append(f"| **consistency `{s_}` {name}, own edges, per pair (doc definition)** @300/600/1000/1500 | "
                     f"{fl(d['test']['consistency'][col])} | " + " | ".join(fl(own_cons(x, s_, col)) for x in rb) + " |")
    for s_ in SEARCHES:
        for col, name in (("peak", "peak"), ("wpeak", "wpeak"), ("mean_w", "mean(wpeak, wpeak_k)")):
            for rate, rn in (("pair_rate", "per pair"), ("module_mean_rate", "per module")):
                L.append(f"| consistency `{s_}` {name}, symmetric (vote) adjacency, {rn} @300/600/1000/1500 | "
                         f"{fl(d['test']['consistency'][col])} | " +
                         " | ".join(fl([x["consistency"][s_][col][str(t)][rate] for t in TOPS]) for x in rb) + " |")
    L.append("\nConsistency = share of the selected modules' counterparts (box -> homography -> IoU >= 0.5) in "
             "adjacent frames that are selected too. Own edges = each image's own verified top-6 candidates (the "
             "doc-8.5 statistic, with the per-pair rate); symmetric = every verified pair in both directions (the "
             "adjacency of the 4.2 vote and of the CNR gate G2); per pair = over all (module, adjacent frame) "
             "correspondences, per module = mean over the selected modules with >= 1 counterpart.\n")
    if res.get("c"):
        cc, de = res["c"], d["extras"]
        L += ["\n## (c) Adjacent frames, doc 8.2\n", "| item | doc | ours |\n|---|---|---|",
              f"| train pairs / images with an adjacent frame | {de['train_pairs']:,} / {de['train_with_adj']} of "
              f"{de['n_train']:,} | {cc['train']['n_pairs']:,} / {cc['train']['n_with_adj']} of "
              f"{cc['train']['n_images']:,} |",
              f"| train GT label consistency hotspot | {de['hot_consistent'][0]:,} / {de['hot_consistent'][1]:,} | "
              f"{cc['train']['hot_consistent'][0]:,} / {cc['train']['hot_consistent'][1]:,} |",
              f"| train GT label consistency solar_panel | {de['panel_consistent'][0]:,} / {de['panel_consistent'][1]:,}"
              f" | {cc['train']['panel_consistent'][0]:,} / {cc['train']['panel_consistent'][1]:,} |",
              f"| test (all 696) pairs / images with an adjacent frame | {de['test_pairs']:,} / {de['test_with_adj']} | "
              f"{cc['test_all']['n_pairs']:,} / {cc['test_all']['n_with_adj']} |",
              f"| test pair kinds | pseudo-gray 0 | {cc['test_all']['pair_kinds']} |",
              f"| pseudo-pseudo pairs inside the all-image search / their images | 288 / 182 | "
              f"{cc['test_all']['pseudo_pairs']} / {cc['test_all']['pseudo_with_adj']} |"]
    if res.get("d"):
        L += ["\n## (d) Sensitivity to the details the doc leaves open\n",
              "Each detail flipped against the configuration; swapped = modules entering (= leaving) the top 850; "
              f"final = top 850 + temporal adds (`{s0}`) of the replace procedure (symmetric difference).\n"]
        for sname, blk in res["d"].items():
            what = ("official boxes (integer vertices, = the doc's v6 boxes)" if sname == "official" else
                    f"`{Path(blk['path']).name}` (paths.base: the boxes V20_select relabels)")
            L += [f"**{what}**: {blk['n_modules']:,} modules ({blk['n_unscored']} unscored); default adds "
                  f"+{blk['default'][R[0]]['n_adds'][s0]}, final {blk['default'][R[0]]['n_final']}.\n",
                  f"| variant | top-850 swapped `{R[0]}` / `{R[1]}` | final set sym. diff | adds | top-1000 overlap |"
                  f"\n|---|---|---|---|---|"]
            for name, x in blk["variants"].items():
                L.append(f"| {name} | {x[R[0]]['top850_swapped']} / {x[R[1]]['top850_swapped']} | "
                         f"{x[R[0]]['final_swapped']} / {x[R[1]]['final_swapped']} | +{x[R[0]]['n_adds'][s0]} / "
                         f"+{x[R[1]]['n_adds'][s0]} | {x[R[0]]['overlap_top1000_peak_mean_w']} / "
                         f"{x[R[1]]['overlap_top1000_peak_mean_w']} |")
            L.append("")
    vd = res["verdict"]
    L += ["\n## Ambiguous readings\n",
          f"Neighbour rule: deviation from the doc on the wpeak_k-dependent quantities (sum of normalised absolute "
          f"errors, adjacency `{s0}`): " + ", ".join(f"`{r}` {vd[r]['total']:.4f}" for r in R) +
          f". " + (f"Indistinguishable (|difference| < 1e-3): the configured `{vd['best']}` is kept." if vd["identical"]
                   else f"Closest: `{vd['best']}`.") + "\n",
          f"Adjacency search: deviation on pairs / images / adds / doc-8.5 peak consistency: " +
          ", ".join(f"`{s_}` {vd['search'][s_]['total']:.4f}" for s_ in SEARCHES) +
          f". Closest: `{vd['best_search']}` (configured `{s0}`).\n"]
    if vd.get("vertex_round"):
        L.append(f"Mask vertex rounding: deviation from the doc-8.4 numbers " +
                 ", ".join(f"`{m_}` {v_:.4f}" for m_, v_ in vd["vertex_round"].items()) +
                 f". Closest: `{vd['best_vertex_round']}` (configured `{cfg_['mask']['vertex_round']}`).\n")
    L.append(f"Reasons of new hotspots (doc 4.1, not a reproduction number): `reasons.mode` = "
             f"`{cfg_['reasons'].get('mode', 'doc')}`, fixed sentence `{cfg_['reasons']['fixed_key']}`.\n")
    return "\n".join(L) + "\n"


def main() -> None:
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("--workers", type=int, default=None)
    ap_.add_argument("--no-extras", action="store_true", help="skip (c), the train / all-test adjacency")
    ap_.add_argument("--no-sensitivity", action="store_true", help="skip (d)")
    args = ap_.parse_args()
    t0 = time.time()
    w = args.workers or K.workers_default()
    c = K.cfg()
    kind = c["select"].get("argsort_kind")
    pal = K.load_palette()
    pj = V.read_json(K.PALETTE_JSON)
    res = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "config": c, "config_reading": c["neighbours"]["reading"],
           "doc": DOC,
           "prep": {"n_pseudo": len(pj["pseudo_keys"]), "n_test_ir": pj["n_test_ir"],
                    "pseudo_equals_v1": pj["pseudo_equals_v1"], "n_samples": pj["n_samples"],
                    "pal0": [round(x, 1) for x in pj["pal"][0]], "pal255": [round(x, 1) for x in pj["pal"][-1]]}}
    res["a"] = part_a(pal, w, kind, raster=not args.no_sensitivity)
    res["b"], ctx = part_b(pal, w, kind)
    res["c"] = None if args.no_extras else part_c(w)
    res["d"] = None if args.no_sensitivity else part_d(ctx, res["b"], w, kind)
    res["verdict"] = verdict(res["a"], res["b"])
    res["sec"] = round(time.time() - t0, 1)
    V.write_json(OUT_JSON, K.nan_to_none(res))
    md = render_md(res)
    V.guard_write(OUT_MD).parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_MD.with_name(f".{OUT_MD.name}.tmp")
    tmp.write_text(md, encoding="utf-8")
    tmp.replace(OUT_MD)
    print(md, flush=True)
    log(f"-> {OUT_MD}, {OUT_JSON}  best reading: {res['verdict']['best']} [{res['sec']}s]")


if __name__ == "__main__":
    main()
