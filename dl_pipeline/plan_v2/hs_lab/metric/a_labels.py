# -*- coding: utf-8 -*-
"""(a) Census of the TRAIN label JSONs: every label string, shape types, vertex counts, reasons per class, and
whether hotspot polygons look like single modules (area vs the neighbouring panel polygons) or like whole rows /
strings.  CPU only, read-only.  Output: a_labels.json + printed tables."""
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlib as M  # noqa: E402

out = {}
grp = M.groups()
for mod in ("EO", "IR"):
    lab = collections.Counter(); st = collections.Counter(); nv = collections.Counter(); keys = collections.Counter()
    reason_by_label = collections.defaultdict(collections.Counter)
    flags = collections.Counter(); desc = collections.Counter(); gid = collections.Counter()
    n_img = 0
    for s in M.stems("train"):
        d = json.load(open(os.path.join(M.DATA, "train", mod, "label", s + ".json"), encoding="utf-8"))
        n_img += 1
        for k in d:
            keys["top:" + k] += 1
        for k, v in (d.get("flags") or {}).items():
            flags[f"{k}={v}"] += 1
        for o in d.get("shapes", []):
            lab[o.get("label")] += 1
            st[o.get("shape_type")] += 1
            nv[len(o.get("points", []))] += 1
            for k in o:
                keys["shape:" + k] += 1
            r = o.get("reason")
            reason_by_label[o.get("label")]["<null>" if r is None else ("<empty>" if not str(r).strip() else "text")] += 1
            if o.get("description"):
                desc[o["description"]] += 1
            if o.get("group_id") is not None:
                gid[str(o["group_id"])] += 1
            for k, v in (o.get("flags") or {}).items():
                flags[f"shape.{k}={v}"] += 1
    out[mod] = {"n_images": n_img, "labels": dict(lab), "shape_types": dict(st),
                "n_vertices": {str(k): v for k, v in sorted(nv.items())}, "keys": dict(keys),
                "reason_presence": {k: dict(v) for k, v in reason_by_label.items()},
                "flags": dict(flags), "descriptions": dict(desc.most_common(20)), "group_ids": dict(gid.most_common(20))}
    print(f"== {mod}: {n_img} label files")
    print("   labels      :", dict(lab))
    print("   shape_types :", dict(st))
    print("   n_vertices  :", dict(sorted(nv.items())))
    print("   reason      :", {k: dict(v) for k, v in reason_by_label.items()})
    print("   flags       :", dict(flags), "| descriptions:", dict(desc.most_common(5)), "| group_id:", dict(gid.most_common(5)))

# ---- hotspot polygons: single module or bigger? compare with the panels of the same image
gt = M.load_train_gt("IR")
rows = []
for key, objs in gt.items():
    hs = [o for o in objs if o["label"] == "hotspot"]
    if not hs:
        continue
    pan = [M.geom(o["points"]) for o in objs if o["label"] == "solar_panel"]
    pan = [g for g in pan if g is not None]
    pa = np.array([g.area for g in pan]) if pan else np.array([])
    allg = [M.geom(o["points"]) for o in objs]
    for o in hs:
        g = M.geom(o["points"])
        if g is None:
            continue
        # nearest 8 panels by centroid distance
        if len(pan):
            d = np.array([g.centroid.distance(q.centroid) for q in pan])
            idx = np.argsort(d)[:8]
            ref = float(np.median(pa[idx]))
        else:
            ref = float("nan")
        # overlap of this hotspot polygon with every OTHER GT polygon of the image (any class)
        ov = 0.0
        for q in allg:
            if q is None or q is g:
                continue
            if q.equals(g):
                continue
            if q.intersects(g):
                ov += q.intersection(g).area
        mrr = g.minimum_rotated_rectangle
        xs, ys = mrr.exterior.coords.xy
        e = [np.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i]) for i in range(4)]
        rows.append({"key": key, "group": grp[M.stem_of(key)], "area": g.area, "ref_panel_area": ref,
                     "ratio": g.area / ref if ref and ref > 0 else float("nan"), "n_pts": len(o["points"]),
                     "overlap_other_gt_frac": ov / g.area, "long": max(e[:2]), "short": min(e[:2]),
                     "rectangularity": g.area / mrr.area, "reason": o.get("reason")})
import pandas as pd  # noqa: E402

df = pd.DataFrame(rows)
print("\n== IR hotspot GT polygons vs the 8 nearest panel polygons of the same image (area ratio)")
print(df.groupby("group")["ratio"].describe(percentiles=[.05, .25, .5, .75, .95]).round(3).to_string())
print("   overall ratio quantiles:", df["ratio"].quantile([.01, .05, .25, .5, .75, .95, .99]).round(3).to_dict())
print("   share with ratio > 1.5 :", round(float((df["ratio"] > 1.5).mean()), 4), " > 2.0:", round(float((df["ratio"] > 2).mean()), 4),
      " < 0.67:", round(float((df["ratio"] < 0.67).mean()), 4))
print("   overlap with other GT polygons (fraction of hotspot area): mean", round(float(df["overlap_other_gt_frac"].mean()), 5),
      " p99", round(float(df["overlap_other_gt_frac"].quantile(.99)), 5), " max", round(float(df["overlap_other_gt_frac"].max()), 4))
print("   vertex counts:", df["n_pts"].value_counts().to_dict())
print("   rectangularity (area / min rotated rect): median", round(float(df["rectangularity"].median()), 4),
      " p5", round(float(df["rectangularity"].quantile(.05)), 4))
print("   size px (short x long side) by group:")
print(df.groupby("group")[["short", "long", "area"]].median().round(1).to_string())
print("\n== hotspot reasons (distinct sentences) per group")
for g_, sub in df.groupby("group"):
    vc = sub["reason"].value_counts()
    print(f"   {g_}: n={len(sub)} distinct={len(vc)}  top: {vc.index[0]}  ({vc.iloc[0]})")
out["hotspot_vs_panel"] = {
    "n": int(len(df)), "ratio_quantiles": {str(k): float(v) for k, v in df["ratio"].quantile([.01, .05, .25, .5, .75, .95, .99]).items()},
    "share_ratio_gt_1.5": float((df["ratio"] > 1.5).mean()), "share_ratio_gt_2": float((df["ratio"] > 2).mean()),
    "share_ratio_lt_0.67": float((df["ratio"] < 0.67).mean()),
    "overlap_other_gt_mean": float(df["overlap_other_gt_frac"].mean()),
    "by_group_median_ratio": {k: float(v) for k, v in df.groupby("group")["ratio"].median().items()}}

# ---- EO crack the same way (context) and class co-occurrence on the same module is impossible to test without
# EO<->IR alignment; we only report image-level co-occurrence
gte = M.load_train_gt("EO")
co = collections.Counter()
for s in M.stems("train"):
    h = any(o["label"] == "hotspot" for o in gt[f"train/IR/image/{s}.jpg"])
    c = any(o["label"] == "crack" for o in gte[f"train/EO/image/{s}.jpg"])
    co[(grp[s], h, c)] += 1
print("\n== image-level co-occurrence (group, IR has hotspot, EO has crack):")
for k in sorted(co):
    print("  ", k, co[k])
# any non-standard label anywhere?
alll = collections.Counter(o["label"] for d in (gt, gte) for v in d.values() for o in v)
print("\n== all label strings over EO+IR:", dict(alll))
out["all_labels"] = dict(alll)
df.to_csv(os.path.join(M.WS, "a_hotspot_gt_polys.csv"), index=False)
json.dump(out, open(os.path.join(M.WS, "a_labels.json"), "w"), ensure_ascii=False, indent=1)
print("saved a_labels.json")
