# -*- coding: utf-8 -*-
"""SMOKE-ONLY helper: synthesise Stage 2/3/4 tables so Stage 5 can be smoke-tested before upstream stages exist.

    AICUP_SMOKE=1 AICUP_PLAN=$HOME/aicup/plan_v1_smoke_s5 python src/stage5_smoke_fake.py [--folds 0,1] [--force]

Refuses to run unless AICUP_SMOKE=1 and AICUP_PLAN points to a tree other than plan_v1 (it must never write fake
tables next to real ones).  Writes, following SCHEMAS.md exactly:
  {PLAN}/oof/candidates.parquet, crop_cls_probs.parquet, reason_mbr.parquet          (smoke stems of --folds)
  {PLAN}/test_preds/candidates.parquet, crop_cls_probs.parquet, reason_mbr.parquet   (first 2*smoke_fold_stems test stems)

OOF candidates are generated from the GT with: corner jitter + slight detector shrink, missed modules (more often
for rare causes), duplicates, merged neighbours, false boxes on the black background, glare false anomalies on
normal panels, and noisy per-source detector confidences (OOF: 4 sources = seg/obb x none/hflip).  Stage-3
probabilities and cause distributions are noisy functions of the truth; Stage-4 rows fuse a second noisy cause
distribution and pick the MBR sentence with reasonbank.  Test candidates come from test mask components
(20 sources = 5 folds x 2 archs x 2 TTA).
crop_cls_probs also carries the thermal_v2 contract columns (FEATURE_COLS_IR + FEATURE_COLS_EO, 0.0 for the other
modality), computed with the REAL thermal_v2 library on the real images: candidate rows via
stage5_engine.v2_features_for_table (de-duplicated neighbour set per image, the same code as the Stage-5 fallback;
test IR on cache/ir_gray, i.e. pseudo-colour test IR in their own domain), GT rows from
cache/thermal_v2_train_gt.parquet.  So the v2 rescue is smoke-tested on realistic 末端亮點 v2 evidence.
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import reasonbank as rb  # noqa: E402
import stage5_decide as D  # noqa: E402
import stage5_engine as E  # noqa: E402

# kind -> (source presence prob, prob a present source predicts the anomaly class, conf Beta(a, b))
KINDS = {
    "panel": (0.92, 0.01, (8, 2)),
    "anom_seen": (0.90, 0.80, (6, 3)),
    "anom_missed": (0.85, 0.10, (5, 3)),
    "dup": (0.30, None, (3, 4)),
    "merged": (0.50, 0.02, (4, 3)),
    "bg": (0.30, 0.05, (2, 5)),
    "glare": (0.92, 0.35, (5, 3)),
}
RARE = ("crack_2", "hotspot_2", "hotspot_3")


def guard():
    if not common.SMOKE or common.PLAN.resolve() == common.PLAN_MAIN.resolve():
        raise SystemExit("stage5_smoke_fake.py is smoke-only: set AICUP_SMOKE=1 and AICUP_PLAN to a private tree")


def rng_for(key: str, salt: int = 0):
    return np.random.default_rng([int(common.cfg().get("seed", 2026)), zlib.crc32(key.encode()), salt])


def quad_mask_frac(q: np.ndarray, mask: np.ndarray) -> float:
    H, W = mask.shape
    x0, y0 = np.floor(q.min(0)).astype(int)
    x1, y1 = np.ceil(q.max(0)).astype(int)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1 + 1, W), min(y1 + 1, H)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    can = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    D._fill(can, q, 1, x0, y0)
    n = can.sum()
    return float((mask[y0:y1, x0:x1] & (can > 0)).sum() / n) if n else 0.0


def jitter(q, rng, rel_sigma, scale=0.985):
    c = q.mean(axis=0)
    s = rel_sigma * np.sqrt(max(common.poly_area(q), 1.0))
    return common.order_quad(c + (q - c) * scale + rng.normal(0, s, (4, 2)))


def det_features(rng, kind: str, n_total: int, q_anom_override=None) -> dict:
    pres, q_anom, (a, b) = KINDS[kind]
    q_anom = q_anom_override if q_anom is None else q_anom
    archs = np.array(["seg", "obb"] * (n_total // 2))
    present = rng.random(n_total) < pres
    if not present.any():
        present[rng.integers(n_total)] = True
    conf = rng.beta(a, b, n_total)
    is_anom = rng.random(n_total) < q_anom
    out = {}
    per_arch = n_total // 2
    for arch in ("seg", "obb"):
        m = present & (archs == arch)
        out[f"f_panel_{arch}"] = float(conf[m & ~is_anom].sum() / per_arch)
        out[f"f_anom_{arch}"] = float(conf[m & is_anom].sum() / per_arch)
    out["f_max_panel"] = float(conf[present & ~is_anom].max(initial=0.0))
    out["f_max_anom"] = float(conf[present & is_anom].max(initial=0.0))
    out["n_src"] = int(present.sum())
    out["n_src_total"] = int(n_total)
    out["f_vote"] = out["n_src"] / n_total
    out["corner_std"] = float(abs(rng.normal(0.02, 0.015)) * (2.0 if kind in ("merged", "bg", "dup") else 1.0))
    return out


def p_anom_for(rng, kind: str, cause: str | None) -> float:
    if kind == "anom_missed":           # missed by the detectors AND (mostly) by the crop classifiers -> v2 rescue case
        return float(rng.beta(2, 6) if cause in RARE else rng.beta(3, 4))
    if kind == "anom_seen" or (kind == "dup" and cause):
        return float(rng.beta(4, 3) if cause in RARE else rng.beta(7, 2))
    return float({"glare": rng.beta(3, 4), "bg": rng.beta(1, 8), "merged": rng.beta(1, 10)}.get(kind, rng.beta(1, 15)))


def cause_dist(rng, label: str, cause: str | None, conc_common=6.0, conc_rare=2.5) -> dict:
    cids = rb.clusters_for(label)
    if cause in cids:
        alpha = np.full(len(cids), 0.5)
        alpha[cids.index(cause)] += conc_rare if cause in RARE else conc_common
    else:
        pr = rb.prior(label)
        alpha = 1.0 + 4.0 * np.array([pr[c] for c in cids])
    p = rng.dirichlet(alpha)
    return {c: round(float(v), 6) for c, v in zip(cids, p)}


def bg_box(rng, mask, side):
    ys, xs = np.nonzero(~mask[::4, ::4])
    if len(xs) == 0:
        return None
    i = rng.integers(len(xs))
    cx, cy = xs[i] * 4, ys[i] * 4
    w, h = side * rng.uniform(0.8, 1.6), side * rng.uniform(0.5, 1.0)
    ang = rng.uniform(-0.2, 0.2)
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    base = np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2
    return common.order_quad(base @ R.T + (cx, cy))


def stage2_extra_features(quads: np.ndarray, areas: np.ndarray, items: list) -> list:
    """Approximations of stage2_candidates.EXTRA_COLS (f_conf_max, f_panel_mean, f_anom_mean, f_anom_ratio,
    f_overlap_max, f_cover_hi, f_conf_rank, f_mean_iou, f_arch_iou) so the optional-feature path is exercised."""
    n = len(items)
    conf = np.array([max(it[2]["f_max_panel"], it[2]["f_max_anom"]) for it in items])
    P = shapely.polygons(quads)
    inter = shapely.area(shapely.intersection(P[:, None], P[None, :]))
    iou = inter / np.maximum(areas[:, None] + areas[None, :] - inter, 1e-9)
    np.fill_diagonal(iou, 0.0)
    out = []
    for i, (_, kind, f, _) in enumerate(items):
        hi = [j for j in range(n) if conf[j] > conf[i] and iou[i, j] > 0]
        cov = (shapely.area(shapely.intersection(P[i], shapely.union_all(P[hi]))) / max(areas[i], 1e-9)) if hi else 0.0
        pm, am = 0.5 * (f["f_panel_seg"] + f["f_panel_obb"]), 0.5 * (f["f_anom_seg"] + f["f_anom_obb"])
        noisy = kind in ("dup", "merged", "bg")
        out.append({"f_conf_max": float(conf[i]), "f_panel_mean": float(pm), "f_anom_mean": float(am),
                    "f_anom_ratio": float(am / max(am + pm, 1e-6)), "f_overlap_max": float(iou[i].max(initial=0.0)),
                    "f_cover_hi": float(cov), "f_conf_rank": float((conf <= conf[i]).mean()),
                    "f_mean_iou": float(np.clip(np.random.default_rng(i).normal(0.75 if noisy else 0.92, 0.05), 0, 1)),
                    "f_arch_iou": float("nan") if f["f_panel_seg"] == 0 or f["f_panel_obb"] == 0 else
                    float(np.clip(0.9 - 0.3 * noisy, 0, 1))})
    return out


def candidate_rows(key: str, mask: np.ndarray, items: list, gt_quads, gt_objs) -> list:
    """items: [(quad, kind, feats, cause_hint)] -> candidate dict rows with geometry + (OOF) GT columns."""
    split, mod, stem = common.parse_key(key)
    rows = []
    if not items:
        return rows
    quads = np.stack([it[0] for it in items])
    areas = D._quad_area(quads)
    med = float(np.median(areas)) if len(areas) else 1.0
    if gt_quads is not None and len(gt_quads):
        P, G = shapely.polygons(quads), shapely.polygons(np.stack(gt_quads))
        inter = shapely.area(shapely.intersection(P[:, None], G[None, :]))
        iou = inter / np.maximum(shapely.area(P)[:, None] + shapely.area(G)[None, :] - inter, 1e-9)
    else:
        iou = None
    extra = stage2_extra_features(quads, areas, items)
    for cid, ((q, kind, f, cause), a) in enumerate(zip(items, areas)):
        L, S = D._sides(q)
        r = {"key": key, "split": split, "mod": mod, "stem": stem, "cand_id": cid, "poly": common.poly_to_json(q),
             **f, **extra[cid], "area": float(a), "aspect": float(L / S), "rel_area": float(a / med),
             "mask_frac": quad_mask_frac(q, mask), "_kind": kind, "_cause": cause}
        if iou is not None:
            j = int(np.argmax(iou[cid]))
            ok = iou[cid, j] >= 0.1
            r.update({"gt_idx": j if ok else -1, "gt_iou": float(iou[cid, j]),
                      "gt_label": gt_objs[j]["label"] if ok else None,
                      "gt_cause": gt_objs[j].get("cause") if ok else None})
        elif split == "train":
            r.update({"gt_idx": -1, "gt_iou": 0.0, "gt_label": None, "gt_cause": None})
        rows.append(r)
    return rows


def fake_oof_image(key: str, gt_objs: list, group: str) -> list:
    split, mod, stem = common.parse_key(key)
    rng = rng_for(key)
    mask = common.load_mask(split, mod, stem)
    gq = [common.quad_from_points(o["points"]) for o in gt_objs]
    items = []
    cents = np.array([q.mean(0) for q in gq]) if gq else np.zeros((0, 2))
    sig = 0.02 if mod == "EO" else 0.03
    normal_group = group in E.NORMAL_GROUPS
    for i, (o, q) in enumerate(zip(gt_objs, gq)):
        anom = o["label"] != "solar_panel"
        cause = o.get("cause")
        p_miss = (0.15 if cause in RARE else 0.06) if anom else 0.04
        if rng.random() < p_miss:
            continue
        if anom:
            kind = "anom_seen" if rng.random() < (0.6 if cause in RARE else 0.8) else "anom_missed"
        else:
            kind = "glare" if (normal_group and rng.random() < 0.03) else "panel"
        items.append((jitter(q, rng, sig), kind, det_features(rng, kind, 4), cause if anom else None))
        if rng.random() < 0.08:                                         # duplicate
            items.append((jitter(q, rng, 2.5 * sig, scale=rng.uniform(0.9, 1.05)), "dup",
                          det_features(rng, "dup", 4, q_anom_override=0.6 if anom else 0.02), cause if anom else None))
        if not anom and len(gq) > 1 and rng.random() < 0.04:            # merged with the nearest neighbour
            d = np.linalg.norm(cents - cents[i], axis=1)
            d[i] = np.inf
            j = int(np.argmin(d))
            if d[j] < 1.6 * np.sqrt(common.poly_area(q)):
                items.append((common.quad_from_points(np.vstack([q, gq[j]])), "merged",
                              det_features(rng, "merged", 4), None))
    side = float(np.median([np.sqrt(common.poly_area(q)) for q in gq])) if gq else 40.0
    for _ in range(rng.integers(0, 3)):                                 # hallucinations on black background
        b = bg_box(rng, mask, side)
        if b is not None:
            items.append((b, "bg", det_features(rng, "bg", 4), None))
    return candidate_rows(key, mask, items, gq, gt_objs)


def fake_test_image(key: str) -> list:
    split, mod, stem = common.parse_key(key)
    rng = rng_for(key)
    mask = common.load_mask(split, mod, stem)
    M = D.MaskInfo(mask)
    items = []
    for c in range(M.n):
        if M.area[c] < 30:
            continue
        q = common.quad_from_mask(M.crop(c))
        if q is None:
            continue
        x, y = M.bbox[c][:2]
        q = common.order_quad(q + (x, y))
        kind = "anom_seen" if rng.random() < 0.04 else "panel"
        cause = None
        if kind != "panel":
            pr = rb.prior(common.ANOM[mod])
            cause = rng.choice(sorted(pr), p=np.array([pr[k] for k in sorted(pr)]) / sum(pr.values()))
        items.append((jitter(q, rng, 0.01), kind, det_features(rng, kind, 20), cause))
        if rng.random() < 0.06:
            items.append((jitter(q, rng, 0.04), "dup", det_features(rng, "dup", 20, q_anom_override=0.05), None))
    side = float(np.median([np.sqrt(common.poly_area(it[0])) for it in items])) if items else 40.0
    for _ in range(rng.integers(0, 3)):
        b = bg_box(rng, mask, side)
        if b is not None:
            items.append((b, "bg", det_features(rng, "bg", 20), None))
    return candidate_rows(key, mask, items, None, None)


def v2_cand_lookup(cand_rows: list, workers: int) -> dict:
    """{(key, cand_id): {V2 column: value}} for fake candidates (real thermal_v2 features)."""
    import pandas as pd
    if not cand_rows:
        return {}
    df = pd.DataFrame(cand_rows).drop(columns=["_kind", "_cause"])
    f = E.v2_features_for_table(df, common.MODS, workers)
    cols = list(E.V2_COLS)
    return {(k, int(c)): dict(zip(cols, map(float, v))) for k, c, v in
            zip(f["key"], f["cand_id"], f[cols].to_numpy(np.float64))}


def v2_gt_lookup(keys: list) -> dict:
    """{(key, gt_idx): {V2 column: value}} for GT rows from stage1b's cache/thermal_v2_train_gt.parquet."""
    import pandas as pd
    p = common.CACHE / "thermal_v2_train_gt.parquet"
    if not p.exists():
        return {}
    cols = list(E.V2_COLS)
    t = pd.read_parquet(p, columns=["key", "gt_idx"] + cols)
    t = t[t["key"].isin(set(keys))].fillna(0.0)                 # other modality NaN in stage1b -> 0.0 (contract)
    return {(k, int(g)): dict(zip(cols, map(float, v))) for k, g, v in
            zip(t["key"], t["gt_idx"], t[cols].to_numpy(np.float64))}


def stage34_rows(cand_rows: list, gt: dict | None, split: str, v2: dict | None = None, v2_gt: dict | None = None):
    """-> (crop_cls_probs rows, reason_mbr rows) following SCHEMAS.md (+ thermal_v2 contract columns)."""
    v2, v2_gt = v2 or {}, v2_gt or {}
    zero = {c: 0.0 for c in E.V2_COLS}
    cls_rows, rsn_rows = [], []
    min_p = float((common.cfg().get("stage4") or {}).get("vlm", {}).get("min_p_anom", 0.05))
    pending = []
    for r in cand_rows:
        rng = rng_for(r["key"], 1000 + r["cand_id"])
        label = common.ANOM[r["mod"]]
        pa = p_anom_for(rng, r["_kind"], r["_cause"])
        pc, ps = (float(np.clip(pa + rng.normal(0, 0.05), 0, 1)) for _ in range(2))
        cp = cause_dist(rng, label, r["_cause"])
        base = {k: r[k] for k in ("key", "split", "mod", "stem")}
        cls_rows.append({**base, "source": "cand", "cand_id": r["cand_id"], "gt_idx": -1,
                         "p_anom_convnext": pc, "p_anom_swin": ps, "p_anom": 0.5 * (pc + ps),
                         "cause_probs": json.dumps(cp), **{f"emb_{j}": float(v) for j, v in enumerate(rng.normal(0, 1, 32))},
                         "ctx_rel_bright": float(rng.normal(0, 1)), **v2.get((r["key"], r["cand_id"]), zero)})
        if 0.5 * (pc + ps) >= min_p:
            pending.append((base, "cand", r["cand_id"], -1, label, cp, rng))
    if gt is not None:
        for key in sorted({r["key"] for r in cand_rows} | set(gt)):
            split_, mod, stem = common.parse_key(key)
            base = {"key": key, "split": split_, "mod": mod, "stem": stem}
            for gi, o in enumerate(gt.get(key, [])):
                rng = rng_for(key, 50000 + gi)
                anom = o["label"] != "solar_panel"
                kind = "anom_seen" if anom else "panel"
                pc = float(np.clip(p_anom_for(rng, kind, o.get("cause")) + rng.normal(0, 0.05), 0, 1))
                cp = cause_dist(rng, common.ANOM[mod], o.get("cause") if anom else None)
                cls_rows.append({**base, "source": "gt", "cand_id": -1, "gt_idx": gi, "p_anom_convnext": pc,
                                 "p_anom_swin": pc, "p_anom": pc, "cause_probs": json.dumps(cp),
                                 **{f"emb_{j}": float(v) for j, v in enumerate(rng.normal(0, 1, 32))},
                                 "ctx_rel_bright": float(rng.normal(0, 1)), **v2_gt.get((key, gi), zero)})
                if anom:
                    pending.append((base, "gt", -1, gi, o["label"], cp, rng))
    for lab in rb.ANOMALY_LABELS:
        items = [x for x in pending if x[4] == lab]
        if not items:
            continue
        cids = rb.clusters_for(lab)
        fused = []
        for base, src, cid, gi, _, cp, rng in items:
            vlm = cause_dist(rng, lab, max(cp, key=cp.get) if rng.random() < 0.7 else None, conc_common=5.0)
            f = np.array([0.5 * cp[c] + 0.5 * vlm[c] for c in cids])
            fused.append((vlm, f / f.sum()))
        sents, exp = rb.mbr_select_batch(np.stack([f for _, f in fused]), lab)
        for (base, src, cid, gi, _, cp, _), (vlm, f), s, e in zip(items, fused, sents, exp):
            rsn_rows.append({**base, "source": src, "cand_id": cid, "gt_idx": gi, "label": lab,
                             "clf_cause_probs": json.dumps(cp), "vlm_cause_probs": json.dumps(vlm),
                             "cause_probs": json.dumps({c: round(float(v), 6) for c, v in zip(cids, f)}),
                             "reason": s, "exp_score": float(e), "argmax_cause": cids[int(np.argmax(f))]})
    return cls_rows, rsn_rows


def write_tables(base: Path, cand_rows, cls_rows, rsn_rows):
    import pandas as pd
    cdf = pd.DataFrame(cand_rows).drop(columns=["_kind", "_cause"])
    common.save_df(cdf, base / "candidates.parquet")
    common.save_df(pd.DataFrame(cls_rows), base / "crop_cls_probs.parquet")
    common.save_df(pd.DataFrame(rsn_rows), base / "reason_mbr.parquet")
    print(f"  {base}: candidates {len(cdf)} ({cdf['key'].nunique()} images), cls {len(cls_rows)}, reason {len(rsn_rows)}")


def main():
    guard()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", default="0,1")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=8, help="CPU processes for the thermal_v2 features")
    args = ap.parse_args()
    folds = [int(x) for x in args.folds.split(",") if x.strip()]
    if (common.OOF / "candidates.parquet").exists() and (common.TEST_PREDS / "reason_mbr.parquet").exists() \
            and not args.force:
        print("fake tables exist - skip (use --force)")
        return
    gt = rb.gt_with_causes(common.load_gt())
    grp = common.groups()
    with common.timed("stage5_smoke_fake/oof"):
        keys = E.keys_for("train", E.train_stems(folds))
        rows = [r for k in keys for r in fake_oof_image(k, gt[k], grp[E.stem_of(k)])]
        cls_rows, rsn_rows = stage34_rows(rows, {k: gt[k] for k in keys}, "train",
                                          v2_cand_lookup(rows, args.workers), v2_gt_lookup(keys))
        write_tables(common.OOF, rows, cls_rows, rsn_rows)
    with common.timed("stage5_smoke_fake/test"):
        keys = E.keys_for("test", E.test_stems())
        rows = [r for k in keys for r in fake_test_image(k)]
        cls_rows, rsn_rows = stage34_rows(rows, None, "test", v2_cand_lookup(rows, args.workers))
        write_tables(common.TEST_PREDS, rows, cls_rows, rsn_rows)


if __name__ == "__main__":
    main()
