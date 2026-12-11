# -*- coding: utf-8 -*-
"""plan_v2 Stage 0 (SCHEMAS_V2.md section 4): inheritance links, strict folds, fold audit, v1 isolation manifest.

    python src/s0v2_setup.py [--steps links,folds,audit,manifest] [--force] [--workers N]

CPU only, ~3 min, resumable (every step skips when its output exists; --force rebuilds). Shared products, always
under ROOT/plan_v2 (V.V2_MAIN):
  links     inherited/*                         symlinks into the read-only plan_v1 tree (never written through)
  folds     splits/folds_v2_strict.{json,csv}   5 folds whose atomic unit is the v1 scene SEGMENT (0/166 split)
  audit     diagnostics/folds_v2_audit.json     leakage of the strict folds vs the v1 folds
  manifest  diagnostics/v1_tree_manifest.json   size/mtime of every v1 file v2 reads + sha256 of plan_v1/src/*.py;
                                                `v2_run_stage.py check` re-computes it (acceptance check 6)
logs/STAGE_0.DONE is written when all four products exist. Refuses to run under AICUP_SMOKE=1 or with
AICUP_PLAN != ROOT/plan_v2 (a smoke tree re-uses the main tree's Stage-0 products).
"""
from __future__ import annotations

import v2common as V  # noqa: I001  (must be the first project import, rule R2)

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

C = V.C
STAGE = "STAGE_0"
FOLDS_CSV = V.V2_SPLITS / "folds_v2_strict.csv"
AUDIT_JSON = V.MAIN_DIAG / "folds_v2_audit.json"
MANIFEST_JSON = V.MAIN_DIAG / "v1_tree_manifest.json"
SCENE_CACHE = V.V2_CACHE / "scratch" / "s0v2" / "scene_dist.npz"
CATCH_ALL_LINKS = ("v1_cache",)             # inherited links that are NOT walked into the manifest's fail scope
N_TRAIN = 1046
N_SEGMENTS = 166

# inherited/<link>  ->  path relative to plan_v1 (SCHEMAS_V2.md section 2)
LINKS = {
    "v1_eo_det_oof/oof_parts": "oof/parts/det_raw_polys",
    "v1_eo_det_oof/test_parts": "test_preds/parts/det_raw_polys",
    "v1_eo_det_oof/oof_det_raw_polys.parquet": "oof/det_raw_polys.parquet",
    "v1_eo_det_oof/test_det_raw_polys.parquet": "test_preds/det_raw_polys.parquet",
    "v1_eo_det_oof/oof_candidates.parquet": "oof/candidates.parquet",
    "v1_eo_det_oof/test_candidates.parquet": "test_preds/candidates.parquet",
    "v1_eo_det_oof/ckpt_seg": "checkpoints/det_eo_seg",
    "v1_eo_det_oof/ckpt_obb": "checkpoints/det_eo_obb",
    "v1_eo_cls_ckpts/cls_eo_crop": "checkpoints/cls_eo_crop",
    "v1_eo_cls_ckpts/oof_crop_cls_probs.parquet": "oof/crop_cls_probs.parquet",
    "v1_eo_cls_ckpts/test_crop_cls_probs.parquet": "test_preds/crop_cls_probs.parquet",
    "v1_eo_cls_ckpts/test_crop_cls_emb_folds.parquet": "test_preds/crop_cls_emb_folds.parquet",
    "v1_bertbank/sentence_bank.json": "cache/sentence_bank.json",
    "v1_bertbank/sentence_bank.npz": "cache/sentence_bank.npz",
    "v1_bertbank/bertscore_129x129.npz": "cache/bertscore_129x129.npz",
    "v1_bertbank/bertscore_hedges.npz": "cache/bertscore_hedges.npz",
    "v0_official_sub.json": "submissions/sub_v0_official_baseline.json",
    "v1_stage4/oof_reason_mbr.parquet": "oof/reason_mbr.parquet",
    "v1_stage4/test_reason_mbr.parquet": "test_preds/reason_mbr.parquet",
    "v1_stage4/oof_stage4_vlm_probs.parquet": "oof/stage4_vlm_probs.parquet",
    "v1_stage4/test_stage4_vlm_probs.parquet": "test_preds/stage4_vlm_probs.parquet",
    "v1_stage4/test_stage4_features.parquet": "test_preds/stage4_features.parquet",
    "v1_stage4/vlm_reason": "checkpoints/vlm_reason",
    "v1_stage4/vlm_scratch": "cache/scratch/stage4",
    "v1_stage5/stage5_best_params.json": "configs/stage5_best_params.json",
    "v1_stage5/oof_stage5_pred_primary.json": "oof/stage5_pred_primary.json",
    "v1_subs/primary.json": "submissions/sub_v1_primary.json",
    "v1_subs/probeB.json": "submissions/sub_v1_probeB_ircolor_obb.json",
    "v1_subs/probeC.json": "submissions/sub_v1_probeC_irgray_v2.json",
    "v1_folds.json": "splits/folds_v1.json",
    "v1_cache": "cache",
}


def log(msg: str) -> None:
    print(f"[s0v2 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ============================================================================ links
def step_links(force: bool = False) -> dict:
    """Create inherited/* (absolute symlinks into plan_v1). A link with a wrong target is replaced; a real file or
    directory in the way is an error; a missing v1 asset is an error listing every missing target."""
    missing = [f"{name} -> {V.V1 / rel}" for name, rel in LINKS.items() if not (V.V1 / rel).exists()]
    if missing:
        raise FileNotFoundError("Stage 0 links: v1 assets missing under " + str(V.V1) + ":\n  " + "\n  ".join(missing))
    n_new = n_ok = n_fix = 0
    for name, rel in LINKS.items():
        link, target = V.INH / name, V.V1 / rel
        if link.is_symlink():
            if os.readlink(link) == str(target) and not force:
                n_ok += 1
                continue
            tmp = link.with_name(f".{link.name}.{os.getpid()}.tmp")
            if tmp.is_symlink():
                tmp.unlink()
            os.symlink(target, tmp)
            os.replace(tmp, link)
            n_fix += 1
            continue
        if link.exists():
            raise FileExistsError(f"{link} exists and is not a symlink - inherited/ must contain links only "
                                  f"(remove it by hand after checking what it is)")
        V.guard_write(link).parent.mkdir(parents=True, exist_ok=True)
        os.symlink(target, link)
        n_new += 1
    for name in LINKS:                                   # every link must resolve INTO plan_v1
        V.inh(name)
        if not V.under_v1(V.INH / name):
            raise RuntimeError(f"{V.INH / name} does not resolve into {V.V1}")
    log(f"links: {len(LINKS)} under {V.INH} ({n_new} created, {n_fix} re-pointed, {n_ok} already correct)")
    return {"n_links": len(LINKS), "created": n_new, "repointed": n_fix}


# ============================================================================ strict folds
def scene_params() -> dict:
    fc = V.cfg()["stage0"]["folds"]
    return {"scene_cluster_thr": float(fc["scene_cluster_thr"]), "scene_unit_thr": float(fc["scene_unit_thr"]),
            "scene_dup_thr": float(fc["scene_dup_thr"]), "scene_shift": int(fc["scene_shift"])}


def segment_links(st: list, Dg: dict, gidx: dict, segment_of: dict, thr: float):
    """Segment-level near-duplicate link mass: L_seg[a, b] = sum over frame pairs (i in a, j in b) of
    (1 - D_ij / thr)_+^2, diagonal 0. Equal to summing the v1 unit-level L over units(a) x units(b) (units are
    nested in segments). -> (sorted segment ids, L_seg)."""
    import numpy as np
    segs = sorted(set(segment_of.values()))
    si = {s: k for k, s in enumerate(segs)}
    L = np.zeros((len(segs), len(segs)))
    for g, D in Dg.items():
        sid = np.array([si[segment_of[st[i]]] for i in gidx[g]])
        w = np.clip(1.0 - np.asarray(D, dtype=np.float64) / thr, 0.0, None) ** 2
        np.fill_diagonal(w, 0.0)
        np.add.at(L, (sid[:, None], sid[None, :]), w)
    np.fill_diagonal(L, 0.0)
    return segs, L


def verify_strict(rows: list, fold_of: dict, segment_of: dict, F: int) -> dict:
    """Hard guarantees of the strict folds (section 4.1 step 5). Raises RuntimeError when one is violated."""
    seg_folds = defaultdict(set)
    for r in rows:
        seg_folds[segment_of[r["stem"]]].add(fold_of[r["stem"]])
    split = sorted(s for s, f in seg_folds.items() if len(f) > 1)
    if split:
        raise RuntimeError(f"strict folds: {len(split)}/{len(seg_folds)} segments span two folds, e.g. {split[:5]}")
    crack = [sum(r["n_crack"] > 0 for r in rows if fold_of[r["stem"]] == f) for f in range(F)]
    hot = [sum(r["n_hotspot"] > 0 for r in rows if fold_of[r["stem"]] == f) for f in range(F)]
    size = [sum(fold_of[r["stem"]] == f for r in rows) for f in range(F)]
    bad = [f for f in range(F) if crack[f] < 1 or hot[f] < 1 or size[f] < 1]
    if bad:
        raise RuntimeError(f"strict folds: fold(s) {bad} lack a crack image or a hotspot image "
                           f"(crack images per fold {crack}, hotspot images per fold {hot}, sizes {size}); "
                           f"raise stage0.folds.restarts or lower stage0.folds.leak_weight")
    return {"segments_split_across_folds": f"0/{len(seg_folds)}", "fold_sizes": size, "crack_imgs": crack,
            "hot_imgs": hot}


def strict_assign(rows: list, segment_of: dict, L_seg, F: int, seed: int, restarts: int, leak_w: float, ex):
    """Fold assignment with the SEGMENT as atomic unit (v1 balancer / FoldObjective, hard penalty per fold lacking
    crack or hotspot GT). rows: v1 train_table() rows; L_seg: (n_seg, n_seg) link matrix in sorted-segment order or
    None; ex: executor with .map(fn, iterable). -> (fold_of {stem: fold}, fold_of_seg, optimizer info)."""
    import stage1_folds_preproc as S1
    segs = sorted(set(segment_of[r["stem"]] for r in rows))
    unit_rows = defaultdict(list)
    for r in rows:
        unit_rows[segment_of[r["stem"]]].append(r)
    if L_seg is not None and L_seg.shape != (len(segs), len(segs)):
        raise ValueError(f"L_seg shape {L_seg.shape} does not match {len(segs)} segments")
    fold_of_seg, opt = S1.assign_folds(segs, unit_rows, F, seed, restarts, ex, L=L_seg, leak_w=leak_w)
    fold_of = {r["stem"]: int(fold_of_seg[segment_of[r["stem"]]]) for r in rows}
    verify_strict(rows, fold_of, segment_of, F)
    return fold_of, {s: int(f) for s, f in fold_of_seg.items()}, opt


def _save_scene_cache(st, Dg, gidx) -> None:
    import numpy as np
    p = V.guard_write(SCENE_CACHE)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.stem}.{os.getpid()}.tmp.npz")
    arrs = {"stems": np.array(st), "groups": np.array(sorted(Dg))}
    for g, D in Dg.items():
        arrs[f"D_{g}"] = np.asarray(D, dtype=np.float64)      # exact: thresholds are re-applied
        arrs[f"idx_{g}"] = np.asarray(gidx[g], dtype=np.int64)
    try:
        np.savez_compressed(tmp, **arrs)
        os.replace(tmp, p)
    finally:
        if tmp.exists():
            tmp.unlink()


def _load_scene_cache(stems_expected: list):
    """(st, Dg, gidx) from the cache written by step_folds, or None when missing / for another stem list."""
    import numpy as np
    if not SCENE_CACHE.exists():
        return None
    z = np.load(SCENE_CACHE, allow_pickle=False)
    st = [str(s) for s in z["stems"]]
    if st != list(stems_expected):
        log(f"WARN scene-distance cache {SCENE_CACHE} was built for another stem list -> recomputing")
        return None
    Dg = {str(g): z[f"D_{g}"].astype(np.float64) for g in z["groups"]}
    gidx = {str(g): z[f"idx_{g}"] for g in z["groups"]}
    return st, Dg, gidx


def _scenes(workers: int):
    """v1 build_scenes with the v2 thresholds (== v1's) in a spawn pool whose workers import v2common first."""
    import stage1_folds_preproc as S1
    with V.pool(workers) as ex:
        out = S1.build_scenes(ex, scene_params())
    return out


def step_folds(force: bool = False, workers: int = 16) -> dict:
    import numpy as np
    import pandas as pd
    import stage1_folds_preproc as S1
    jpath = V.folds_path()
    if jpath.exists() and FOLDS_CSV.exists() and not force:
        d = V.read_json(jpath)
        log(f"folds: exists -> skip ({jpath}; {d['meta'].get('segments_split_across_folds', '?')} segments split)")
        return d["meta"]
    fc = V.cfg()["stage0"]["folds"]
    if fc.get("atomic_unit", "segment") != "segment":
        raise ValueError("stage0.folds.atomic_unit must be 'segment' (the strict folds never split a segment)")
    F, seed = V.n_folds(), int(V.cfg().get("seed", 2026))
    p = scene_params()
    v1 = V.read_json(V.inh("v1_folds.json"))
    v1_fold = {s: int(f) for s, f in v1["fold_of"].items()}
    v1_seg, v1_unit = v1["meta"]["segment_of"], v1["meta"]["scene_of"]

    with V.pool(workers) as ex:
        rows, st, Dg, gidx, unit_of, segment_of, units, L = S1.build_scenes(ex, p)
        if set(st) != set(v1_fold):
            raise RuntimeError(f"train stems ({len(st)}) differ from the stems of folds_v1.json ({len(v1_fold)})")
        seg_src = "recomputed"
        if segment_of != v1_seg:
            n_diff = sum(segment_of[s] != v1_seg[s] for s in st)
            if fc.get("assert_same_segments_as_v1", True):
                log(f"WARN recomputed segment_of differs from folds_v1.json on {n_diff} stems -> using v1's segments "
                    f"and units (the {len(set(v1_seg.values()))} v1 segment ids are the contract)")
                segment_of, unit_of, seg_src = dict(v1_seg), dict(v1_unit), "v1"
            else:
                log(f"WARN recomputed segment_of differs from folds_v1.json on {n_diff} stems "
                    f"(assert_same_segments_as_v1 is false -> keeping the recomputed segments)")
        elif unit_of != v1_unit:
            log("WARN recomputed units (scene_of) differ from folds_v1.json although the segments agree")
        thr = p["scene_cluster_thr"]
        segs, L_seg = segment_links(st, Dg, gidx, segment_of, thr)
        seg_of_unit = defaultdict(set)
        for s in st:
            seg_of_unit[unit_of[s]].add(segment_of[s])
        n_unit_split = sum(len(v) > 1 for v in seg_of_unit.values())
        if n_unit_split == 0 and seg_src == "recomputed":    # contract formula: L_seg = sum of L over the units
            si = {s: k for k, s in enumerate(segs)}
            u2s = np.array([si[next(iter(seg_of_unit[u]))] for u in units])
            L2 = np.zeros_like(L_seg)
            np.add.at(L2, (u2s[:, None], u2s[None, :]), L)
            np.fill_diagonal(L2, 0.0)
            if not np.allclose(L2, L_seg, rtol=1e-9, atol=1e-9):
                raise RuntimeError("segment link matrix: frame-pair sum and unit-level sum disagree "
                                   f"(max |diff| {np.abs(L2 - L_seg).max():.3g})")
        with C.timed("stage0/folds/balance"):
            fold_of, fold_of_seg, opt = strict_assign(rows, segment_of, L_seg, F, seed, int(fc["restarts"]),
                                                      float(fc["leak_weight"]), ex)
    if len(fold_of) != len(C.stems("train")) or set(fold_of) != set(C.stems("train")):
        raise RuntimeError(f"strict folds cover {len(fold_of)} stems, train has {len(C.stems('train'))}")
    if len(fold_of) != N_TRAIN:
        raise RuntimeError(f"strict folds: {len(fold_of)} stems, expected {N_TRAIN}")
    n_seg = len(set(segment_of.values()))
    if n_seg != N_SEGMENTS:
        raise RuntimeError(f"strict folds: {n_seg} segments, expected {N_SEGMENTS} (the v1 segments)")
    hard = verify_strict(rows, fold_of, segment_of, F)

    table = S1.fold_table(rows, fold_of, F)
    leak, _ = S1.leakage_report(st, Dg, gidx, fold_of, unit_of, segment_of, p)
    usz, ssz = Counter(unit_of.values()), Counter(segment_of.values())
    per_group = {}
    for g, idx in gidx.items():
        us = [usz[u] for u in {unit_of[st[i]] for i in idx}]
        ss = [ssz[u] for u in {segment_of[st[i]] for i in idx}]
        per_group[g] = {"images": int(len(idx)), "units": len(us), "max_unit": max(us), "segments": len(ss),
                        "max_segment": max(ss), "folds_present": sorted({fold_of[st[i]] for i in idx}),
                        "images_per_fold": [sum(fold_of[st[i]] == f for i in idx) for f in range(F)]}
    meta = {
        "seed": seed, "n_folds": F, "atomic_unit": "segment",
        "method": "v1 scene segments (complete linkage @scene_cluster_thr U single link @scene_dup_thr on "
                  "shift-tolerant EO+IR thumbnails) as atomic units -> v1 stratified multi-objective balancer with "
                  "the segment-level same-scene link penalty (best of restarts)",
        "scene_cluster_thr": p["scene_cluster_thr"], "scene_unit_thr": p["scene_unit_thr"],
        "scene_dup_thr": p["scene_dup_thr"], "scene_shift": p["scene_shift"],
        "leak_weight": float(fc["leak_weight"]), "restarts": int(fc["restarts"]),
        "segments_source": seg_src, "n_units": len(usz), "units_split_across_segments": int(n_unit_split),
        "n_segments": n_seg, "segment_size_hist": dict(sorted(Counter(ssz.values()).items())),
        "segments_split_across_folds": hard["segments_split_across_folds"],
        "per_group": per_group, "per_fold": table, "optimizer": opt, "leakage": leak,
        "fold_of_segment": fold_of_seg,
        "scene_of": unit_of, "segment_of": segment_of, "v1_fold_of": v1_fold,
    }
    _save_scene_cache(st, Dg, gidx)
    cpath = V.guard_write(FOLDS_CSV)
    cpath.parent.mkdir(parents=True, exist_ok=True)
    tmp = cpath.with_name(f".{cpath.name}.{os.getpid()}.tmp")
    try:
        pd.DataFrame([{"stem": r["stem"], "group": r["group"], "scene": unit_of[r["stem"]],
                       "segment": segment_of[r["stem"]], "fold": fold_of[r["stem"]], "v1_fold": v1_fold[r["stem"]],
                       "n_panel_eo": r["n_panel_eo"], "n_crack": r["n_crack"], "n_panel_ir": r["n_panel_ir"],
                       "n_hotspot": r["n_hotspot"]} for r in rows]).to_csv(tmp, index=False)
        os.replace(tmp, cpath)
    finally:
        if tmp.exists():
            tmp.unlink()
    V.write_json(jpath, {"fold_of": fold_of, "meta": meta})      # the json last: its existence means "folds done"
    V._folds_json.cache_clear(); V.fold_of.cache_clear(); V.segment_of.cache_clear(); V._fold_lists.cache_clear()
    C.fold_of.cache_clear()
    log(f"folds: {len(fold_of)} stems, {n_seg} segments ({seg_src}), split {hard['segments_split_across_folds']}, "
        f"sizes {hard['fold_sizes']}, crack imgs {hard['crack_imgs']}, hotspot imgs {hard['hot_imgs']}, "
        f"cut link frac {opt['cut_link_frac']:.4f}, cost {opt['cost']:.4f}")
    log(f"folds: leakage {json.dumps(leak['close_pairs_cross_fold'])}")
    return meta


# ============================================================================ audit
def _gt_causes() -> dict:
    """stem -> list of cause-cluster ids of its anomaly GT objects (bank lookup only, never live BERTScore: R10)."""
    import reasonbank as RB
    b = RB.load_bank()
    gt = C.load_gt()
    out = {}
    for s in C.stems("train"):
        cs = []
        for mod in C.MODS:
            for o in gt[C.key_of("train", mod, s)]:
                if o["label"] not in RB.ANOMALY_LABELS:
                    continue
                i = b["sent_index"].get((o.get("reason") or "").strip())
                cs.append(b["sent_cluster"][i] if i is not None and b["labels"][i] == o["label"]
                          else f"{o['label']}_unmatched")
        out[s] = cs
    return out


def cross_fold_pairs(st, Dg, gidx, fold_maps: dict, thresholds) -> dict:
    """{"0.06": {name: [n_cross, n_pairs]}}: frame pairs of one group closer than the threshold, and how many of
    them sit in different folds, for each fold map."""
    import numpy as np
    out = {f"{float(t):g}": {k: [0, 0] for k in fold_maps} for t in thresholds}
    for g, D in Dg.items():
        idx = gidx[g]
        iu = np.triu_indices(len(idx), 1)
        d = np.asarray(D)[iu]
        for name, fo in fold_maps.items():
            f = np.array([fo[st[i]] for i in idx])
            cross = f[iu[0]] != f[iu[1]]
            for t in thresholds:
                close = d < float(t)
                r = out[f"{float(t):g}"][name]
                r[0] += int((close & cross).sum())
                r[1] += int(close.sum())
    return out


def step_audit(force: bool = False, workers: int = 16) -> dict:
    import numpy as np
    from scipy.sparse.csgraph import connected_components
    import stage1_folds_preproc as S1
    if AUDIT_JSON.exists() and not force and AUDIT_JSON.stat().st_mtime >= V.folds_path().stat().st_mtime:
        log(f"audit: exists -> skip ({AUDIT_JSON})")
        return V.read_json(AUDIT_JSON)
    d = V.read_json(V.folds_path())
    fold_of = {s: int(f) for s, f in d["fold_of"].items()}
    meta = d["meta"]
    segment_of, unit_of = meta["segment_of"], meta["scene_of"]
    v1_fold = {s: int(f) for s, f in meta["v1_fold_of"].items()}
    F = int(meta["n_folds"])
    rows = S1.train_table()
    st = [r["stem"] for r in rows]
    cached = _load_scene_cache(st)
    if cached is None:
        log("audit: scene distances not cached -> recomputing (v1 build_scenes)")
        _, st2, Dg, gidx, _, _, _, _ = _scenes(workers)
        if st2 != st:
            raise RuntimeError("build_scenes returned another stem order than train_table()")
        _save_scene_cache(st, Dg, gidx)
    else:
        _, Dg, gidx = cached
    fc = V.cfg()["stage0"]["folds"]
    thr = float(fc["scene_cluster_thr"])
    hard = verify_strict(rows, fold_of, segment_of, F)

    unit_folds = defaultdict(set)
    for s in st:
        unit_folds[unit_of[s]].add(fold_of[s])
    n_unit_split = sum(len(v) > 1 for v in unit_folds.values())
    pairs = cross_fold_pairs(st, Dg, gidx, {"v1": v1_fold, "v2": fold_of}, fc["audit_thresholds"])
    rates = {t: {k: round(v[0] / max(v[1], 1), 4) for k, v in r.items()} for t, r in pairs.items()}

    n_comp = max_comp = comp_split = 0                    # single-link alternative at the segment threshold
    for g, D in Dg.items():
        idx = gidx[g]
        A = np.asarray(D) < thr
        np.fill_diagonal(A, False)
        k, lab = connected_components(A, directed=False)
        n_comp += int(k)
        max_comp = max(max_comp, int(np.bincount(lab).max()))
        f = np.array([fold_of[st[i]] for i in idx])
        comp_split += sum(len(set(f[lab == c].tolist())) > 1 for c in range(k))

    per_fold = {}
    for f in range(F):
        rs = [r for r in rows if fold_of[r["stem"]] == f]
        per_fold[str(f)] = {"images": len(rs), "n_panel_eo": sum(r["n_panel_eo"] for r in rs),
                            "n_crack": sum(r["n_crack"] for r in rs), "n_panel_ir": sum(r["n_panel_ir"] for r in rs),
                            "n_hotspot": sum(r["n_hotspot"] for r in rs),
                            "crack_imgs": sum(r["n_crack"] > 0 for r in rs),
                            "hot_imgs": sum(r["n_hotspot"] > 0 for r in rs),
                            "segments": len({segment_of[r["stem"]] for r in rs}),
                            "groups": dict(sorted(Counter(r["group"] for r in rs).items()))}
    hot_segs = [len({segment_of[r["stem"]] for r in rows if fold_of[r["stem"]] == f and r["n_hotspot"] > 0})
                for f in range(F)]
    crack_segs = [len({segment_of[r["stem"]] for r in rows if fold_of[r["stem"]] == f and r["n_crack"] > 0})
                  for f in range(F)]
    causes = _gt_causes()
    cause_per_fold = defaultdict(lambda: [0] * F)
    for s in st:
        for c in causes[s]:
            cause_per_fold[c][fold_of[s]] += 1
    cause_per_fold = {c: v for c, v in sorted(cause_per_fold.items())}
    single = sorted(c for c, v in cause_per_fold.items() if sum(x > 0 for x in v) == 1)

    key06 = f"{0.06:g}"
    acc = None
    if key06 in rates:
        acc = {"rule": "cross-fold pair rate at D < 0.06 below v1's (WARN, not FAIL)",
               "v1": rates[key06]["v1"], "v2": rates[key06]["v2"], "passed": rates[key06]["v2"] < rates[key06]["v1"]}
    out = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "segments_split_across_folds": hard["segments_split_across_folds"],
        "units_split": f"{n_unit_split}/{len(unit_folds)}",
        "fold_sizes": hard["fold_sizes"],
        "per_fold": per_fold,
        "cross_fold_pairs": pairs,
        "cross_fold_pair_rate": rates,
        "single_link": {"threshold": thr, "n_components": n_comp, "max_component_images": max_comp,
                        "components_split_by_strict_folds": int(comp_split), "cross_fold_pairs_if_atomic": 0},
        "moved_from_v1": int(sum(fold_of[s] != v1_fold[s] for s in st)),
        "hotspot_segments_per_fold": hot_segs,
        "crack_segments_per_fold": crack_segs,
        "cause_per_fold": cause_per_fold,
        "single_fold_causes": single,
        "acceptance": acc,
        "v1_segments_split_across_folds": (V.read_json(V.inh("v1_folds.json"))["meta"]["leakage"]
                                           .get("segments_split_across_folds")),
    }
    V.write_json(AUDIT_JSON, out)
    log(f"audit: segments split {out['segments_split_across_folds']} (v1: {out['v1_segments_split_across_folds']}), "
        f"units split {out['units_split']}, moved from v1 {out['moved_from_v1']}/{len(st)} stems")
    log(f"audit: cross-fold pair rates {json.dumps(rates)}")
    log(f"audit: single-link components {n_comp} (max {max_comp} images, {comp_split} split by the strict folds); "
        f"hotspot segments per fold {hot_segs}; single-fold causes {single}")
    if acc is not None and not acc["passed"]:
        log(f"WARN acceptance: cross-fold pair rate at D<0.06 is {acc['v2']:.4f}, not below v1's {acc['v1']:.4f}")
    return out


# ============================================================================ v1 isolation manifest
def _stat_entry(path: str) -> list:
    try:
        s = os.stat(path)
    except OSError:
        s = os.lstat(path)                               # dangling symlink inside plan_v1
    return [int(s.st_size), int(s.st_mtime_ns)]


def _walk(top: str):
    """Yield every file below `top` (or `top` itself when it is a file), skipping __pycache__ directories.
    Symlinked directories are recorded as one entry and not followed. os.walk + os.stat only."""
    if not os.path.isdir(top):
        if os.path.lexists(top):
            yield top
        return
    for dp, dns, fns in os.walk(top, followlinks=False):
        dns[:] = sorted(d for d in dns if d != "__pycache__")
        for d in dns:
            if os.path.islink(os.path.join(dp, d)):
                yield os.path.join(dp, d)
        for fn in sorted(fns):
            yield os.path.join(dp, fn)


def _inherited_targets(inh_root: str, v1_real: str) -> list:
    """realpaths (inside plan_v1) of every symlink under inherited/, except the catch-all links."""
    out = []
    if not os.path.isdir(inh_root):
        return out
    for dp, dns, fns in os.walk(inh_root, followlinks=False):
        for n in sorted(dns + fns):
            p = os.path.join(dp, n)
            if not os.path.islink(p):
                continue
            if os.path.relpath(p, inh_root) in CATCH_ALL_LINKS:
                continue
            t = os.path.realpath(p)
            if t == v1_real or t.startswith(v1_real + os.sep):
                out.append(t)
    return out


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(v1_root=None, inh_root=None, mcfg: dict | None = None) -> dict:
    """Snapshot of the plan_v1 tree (section 4.3). fail scope = files reachable through inherited/* (except
    v1_cache) + stage0.manifest.fail_paths: {rel: [size, mtime_ns]}; src_sha256 of plan_v1/src/*.py; warn scope =
    stage0.manifest.warn_dirs minus the fail scope: per-dir summary + per-file [size, mtime_ns]. No file is opened
    except src/*.py for hashing; __pycache__ is skipped everywhere."""
    v1_real = os.path.realpath(V.V1 if v1_root is None else v1_root)
    inh_root = str(V.INH if inh_root is None else inh_root)
    m = V.cfg()["stage0"]["manifest"] if mcfg is None else mcfg
    fail: dict = {}
    tops = []
    if m.get("fail_inherited_links", True):
        tops += _inherited_targets(inh_root, v1_real)
    missing = []
    for rel in m.get("fail_paths", []):
        p = os.path.join(v1_real, rel)
        if not os.path.lexists(p):
            missing.append(rel)
        tops.append(p)
    for top in sorted(set(tops)):
        for p in _walk(top):
            fail[os.path.relpath(p, v1_real)] = _stat_entry(p)
    src_sha = {}
    if m.get("hash_src_py", True):
        src_dir = os.path.join(v1_real, "src")
        if os.path.isdir(src_dir):
            for fn in sorted(os.listdir(src_dir)):
                if fn.endswith(".py") and os.path.isfile(os.path.join(src_dir, fn)):
                    src_sha[fn] = sha256_file(os.path.join(src_dir, fn))
    warn, warn_files = {}, {}
    for d in m.get("warn_dirs", []):
        n = tot = mx = 0
        for p in _walk(os.path.join(v1_real, d)):
            rel = os.path.relpath(p, v1_real)
            if rel in fail:
                continue
            e = _stat_entry(p)
            warn_files[rel] = e
            n, tot, mx = n + 1, tot + e[0], max(mx, e[1])
        warn[d] = {"n_files": n, "total_bytes": tot, "max_mtime": mx}
    return {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "v1_root": v1_real, "n_fail_files": len(fail),
            "n_warn_files": len(warn_files), "missing_fail_paths": missing, "fail": fail, "src_sha256": src_sha,
            "warn": warn, "warn_files": warn_files}


def _diff(old: dict, new: dict) -> dict:
    return {"added": sorted(set(new) - set(old)), "removed": sorted(set(old) - set(new)),
            "changed": sorted(k for k in set(old) & set(new) if list(old[k]) != list(new[k]))}


def diff_manifest(old: dict, new: dict) -> dict:
    """{"fail": {added, removed, changed}, "src": {...}, "warn": {...}, "n_fail", "n_warn"}. `fail` + `src` are the
    FAIL scope (files v2 reads / v1 code); `warn` lists changes in the other v1 directories (probe outputs)."""
    fail = _diff(old.get("fail", {}), new.get("fail", {}))
    src = _diff({k: [v] for k, v in old.get("src_sha256", {}).items()},
                {k: [v] for k, v in new.get("src_sha256", {}).items()})
    # a file that moved between the scopes (e.g. a new inherited link) is judged in the scope it has NOW
    warn = _diff({k: v for k, v in old.get("warn_files", {}).items() if k not in new.get("fail", {})},
                 {k: v for k, v in new.get("warn_files", {}).items() if k not in old.get("fail", {})})
    return {"fail": fail, "src": src, "warn": warn,
            "n_fail": sum(len(v) for v in fail.values()) + sum(len(v) for v in src.values()),
            "n_warn": sum(len(v) for v in warn.values())}


def step_manifest(force: bool = False) -> dict:
    if MANIFEST_JSON.exists() and not force:
        old = V.read_json(MANIFEST_JSON)
        log(f"manifest: exists -> baseline of {old.get('time')} kept ({MANIFEST_JSON}; --force re-baselines)")
        return old
    with C.timed("stage0/manifest"):
        man = build_manifest()
    if man["missing_fail_paths"]:
        raise FileNotFoundError(f"manifest: stage0.manifest.fail_paths missing under {V.V1}: "
                                f"{man['missing_fail_paths']}")
    if MANIFEST_JSON.exists():
        # --force re-baselines: never drop the evidence of a plan_v1 change silently (acceptance check 6)
        old = V.read_json(MANIFEST_JSON)
        d = diff_manifest(old, man)
        if d["n_fail"]:
            prev = MANIFEST_JSON.with_name(f"v1_tree_manifest.prev_{time.strftime('%Y%m%d_%H%M%S')}.json")
            V.write_json(prev, old)
            ex = {k: v[:5] for k, v in {**d["fail"], **{f"src_{k}": v for k, v in d["src"].items()}}.items() if v}
            log(f"WARN manifest: re-baselining although {d['n_fail']} fail-scope file(s) of plan_v1 changed since "
                f"{old.get('time')}: {json.dumps(ex, ensure_ascii=False)} -> previous baseline kept as {prev}")
        elif d["n_warn"]:
            log(f"manifest: re-baselining; {d['n_warn']} warn-scope file(s) of plan_v1 changed since {old.get('time')}")
    V.write_json(MANIFEST_JSON, man)
    log(f"manifest: {man['n_fail_files']} fail-scope files, {len(man['src_sha256'])} src/*.py hashes, "
        f"{man['n_warn_files']} warn-scope files -> {MANIFEST_JSON}")
    return man


# ============================================================================ main
STEPS = ("links", "folds", "audit", "manifest")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--force", action="store_true", help="rebuild the outputs of the selected steps")
    ap.add_argument("--workers", type=int, default=None, help="default: run.workers of v2.yaml")
    a = ap.parse_args()
    steps = [s.strip() for s in a.steps.split(",") if s.strip()]
    bad = [s for s in steps if s not in STEPS]
    if bad:
        ap.error(f"unknown step(s) {bad}; choose from {STEPS}")
    if V.SMOKE or V.V2.resolve() != V.V2_MAIN.resolve():
        print(f"s0v2_setup: Stage 0 builds SHARED products and only runs in the main tree: AICUP_SMOKE must be unset "
              f"and AICUP_PLAN must be {V.V2_MAIN} (got AICUP_SMOKE={int(V.SMOKE)}, AICUP_PLAN={V.V2}). Run it as: "
              f"env -u AICUP_SMOKE -u AICUP_PLAN python src/s0v2_setup.py", file=sys.stderr)
        return 2
    workers = a.workers or int(V.cfg().get("run", {}).get("workers", 16))
    workers = max(1, min(workers, os.cpu_count() or 1))
    t0 = time.time()
    info = {}
    flag = V.MAIN_LOGS / f"{STAGE}.DONE"
    products = [V.folds_path(), FOLDS_CSV, AUDIT_JSON, MANIFEST_JSON] + [V.INH / n for n in LINKS]
    complete_before = flag.exists() and all(p.exists() for p in products)
    if "links" in steps:
        info["links"] = step_links(a.force)
    if "folds" in steps:
        m = step_folds(a.force, workers)
        info["folds"] = {"n_segments": m["n_segments"], "split": m.get("segments_split_across_folds"),
                         "cut_link_frac": m["optimizer"]["cut_link_frac"]}
    if "audit" in steps:
        au = step_audit(a.force, workers)
        info["audit"] = {"segments_split_across_folds": au["segments_split_across_folds"],
                         "units_split": au["units_split"], "moved_from_v1": au["moved_from_v1"],
                         "cross_fold_pair_rate": au["cross_fold_pair_rate"]}
    if "manifest" in steps:
        man = step_manifest(a.force)
        info["manifest"] = {"n_fail_files": man["n_fail_files"], "n_warn_files": man["n_warn_files"],
                            "time": man["time"]}
    missing = [str(p) for p in products if not p.exists()]
    if missing:
        log(f"{STAGE} not marked: {len(missing)} product(s) still missing, e.g. {missing[:3]} (run the other steps)")
        return 0
    au = V.read_json(AUDIT_JSON)
    if not str(au["segments_split_across_folds"]).startswith("0/"):
        raise RuntimeError(f"audit reports split segments: {au['segments_split_across_folds']}")
    if complete_before and not a.force:
        log(f"{STAGE} already marked ({flag}); every product existed, nothing rebuilt")
        return 0
    V.mark_done(STAGE, {"sec": round(time.time() - t0, 1), "steps": steps, **info})
    log(f"{STAGE} done in {time.time() - t0:.0f}s -> {flag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
