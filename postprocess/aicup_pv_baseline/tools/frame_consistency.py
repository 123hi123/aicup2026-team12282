# -*- coding: utf-8 -*-
"""連續畫面一致性：同一片模組在相鄰畫面（近重複影像）是否維持同一標籤，以及跨畫面合併亮點能否改善判斷。

    python tools/frame_consistency.py --root data/train --groups data/train_groups.csv
    python tools/frame_consistency.py --root data/test --test     # 只統計測試集有多少近重複畫面

近重複畫面：縮圖相關係數前 K 名候選，再用 ORB + RANSAC 單應性確認（內點數 >= MIN_INL）。
模組對應：把 A 畫面模組多邊形用單應性轉到 B，與 B 的模組 IoU >= 0.5 視為同一片。
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np
from shapely.geometry import Polygon
from sklearn.metrics import roc_auc_score

K, MIN_INL = 6, 40


def load_img(path):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def thumb(g):
    t = cv2.resize(g, (48, 36), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    t -= t.mean()
    return t / (np.linalg.norm(t) + 1e-6)


def robust_z(a):
    med = np.nanmedian(a)
    return (a - med) / max(np.nanmedian(np.abs(a - med)) * 1.4826, 1.0)


def mods_of(label_path, img):
    with open(label_path, encoding="utf-8") as f:
        shapes = [s for s in json.load(f)["shapes"] if s["label"] in ("solar_panel", "hotspot") and len(s["points"]) >= 3]
    out = []
    for s in shapes:
        p = Polygon(s["points"])
        p = p if p.is_valid else p.buffer(0)
        m = np.zeros(img.shape, np.uint8)
        cv2.fillPoly(m, [np.round(np.array(s["points"])).astype(np.int32)], 1)
        v = img[m > 0]
        out.append(dict(poly=p, y=int(s["label"] == "hotspot"), spot=np.percentile(v, 99.5) if v.size >= 30 else np.nan))
    sp = robust_z(np.array([o["spot"] for o in out])) if out else []
    for o, z in zip(out, sp):
        o["z"] = z
    return out


def warp_poly(p, H):
    pts = np.array(p.exterior.coords, np.float32).reshape(-1, 1, 2)
    q = Polygon(cv2.perspectiveTransform(pts, H).reshape(-1, 2))
    return q if q.is_valid else q.buffer(0)


def iou(a, b):
    i = a.intersection(b).area
    u = a.area + b.area - i
    return i / u if u > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/train")
    ap.add_argument("--groups", default="data/train_groups.csv")
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    d = os.path.join(args.root, "IR", "image")
    stems = sorted(f[:-4] for f in os.listdir(d))
    g_of = {}
    if not args.test:
        with open(args.groups, encoding="utf-8-sig") as f:
            g_of = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    imgs = {s: load_img(os.path.join(d, s + ".jpg")) for s in stems}
    T = np.stack([thumb(imgs[s]) for s in stems])
    C = T @ T.T
    np.fill_diagonal(C, -1)
    orb = cv2.ORB_create(1500)
    kp = {s: orb.detectAndCompute(imgs[s], None) for s in stems}
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    pairs = {}
    for i, a in enumerate(stems):
        for j in np.argsort(-C[i])[:K]:
            b = stems[j]
            if (b, a) in pairs or (a, b) in pairs or imgs[a].shape != imgs[b].shape:
                continue
            (ka, da), (kb, db) = kp[a], kp[b]
            if da is None or db is None or len(ka) < 20 or len(kb) < 20:
                continue
            m = bf.match(da, db)
            if len(m) < MIN_INL:
                continue
            pa = np.float32([ka[x.queryIdx].pt for x in m])
            pb = np.float32([kb[x.trainIdx].pt for x in m])
            H, inl = cv2.findHomography(pa, pb, cv2.RANSAC, 4.0)
            if H is not None and inl.sum() >= MIN_INL:
                pairs[(a, b)] = H
    linked = {s for p in pairs for s in p}
    print(f"影像 {len(stems)} 張；近重複配對 {len(pairs)} 組；有至少一個相鄰畫面的影像 {len(linked)} 張 ({len(linked)/len(stems):.0%})")
    if args.test:
        col = [s for s in stems if float(np.abs(np.diff(cv2.imdecode(np.fromfile(os.path.join(d, s + '.jpg'), np.uint8), cv2.IMREAD_COLOR).astype(np.int16), axis=2)).mean()) > 2.0]
        colset = set(col)
        print(f"彩色 {len(col)} 張，其中有相鄰畫面 {len(linked & colset)} 張；彩色-彩色配對 {sum(a in colset and b in colset for a, b in pairs)}，彩色-灰階配對 {sum((a in colset) != (b in colset) for a, b in pairs)}")
        return

    mods = {s: mods_of(os.path.join(args.root, "IR", "label", s + ".json"), imgs[s]) for s in stems}
    same = {0: [0, 0], 1: [0, 0]}  # y_A -> [同標籤, 不同]
    nbr_z = {}  # (stem, idx) -> list of matched z
    by_g = {}
    for (a, b), H in pairs.items():
        if g_of.get(a) != g_of.get(b):
            continue
        Hs = [(a, b, H), (b, a, np.linalg.inv(H))]
        for s, t, h in Hs:
            tp = [o["poly"] for o in mods[t]]
            for i, o in enumerate(mods[s]):
                try:
                    w = warp_poly(o["poly"], h)
                except Exception:
                    continue
                best, bj = 0.0, -1
                c = w.centroid
                for j, q in enumerate(tp):
                    if q.distance(c) > 50:
                        continue
                    v = iou(w, q)
                    if v > best:
                        best, bj = v, j
                if best < 0.5:
                    continue
                o2 = mods[t][bj]
                k = int(o["y"] == o2["y"])
                same[o["y"]][0 if k else 1] += 1
                gg = by_g.setdefault(g_of.get(s, "?"), {0: [0, 0], 1: [0, 0]})
                gg[o["y"]][0 if k else 1] += 1
                nbr_z.setdefault((s, i), []).append(o2["z"])
    print("\n同一片模組在相鄰畫面的標籤一致率（A 畫面標籤 → B 畫面同標籤比例）")
    for y, nm in ((1, "熱斑"), (0, "正常")):
        a_, b_ = same[y]
        print(f"  {nm}: {a_}/{a_+b_} = {a_/max(a_+b_,1):.3f}")
    for g in sorted(by_g):
        h, n = by_g[g][1], by_g[g][0]
        print(f"  {g}: 熱斑一致 {h[0]}/{sum(h)}  正常一致 {n[0]}/{sum(n)}")

    ys, z1, zmx, zmean, grp = [], [], [], [], []
    for s in stems:
        for i, o in enumerate(mods[s]):
            if (s, i) not in nbr_z or np.isnan(o["z"]):
                continue
            nz = [v for v in nbr_z[(s, i)] if not np.isnan(v)]
            if not nz:
                continue
            ys.append(o["y"]); z1.append(o["z"]); grp.append(g_of.get(s, "?"))
            zmean.append(np.mean([o["z"]] + nz)); zmx.append(np.min([o["z"]] + nz))
    ys, grp = np.array(ys), np.array(grp)
    print(f"\n有對應模組的樣本 {len(ys)}（熱斑 {ys.sum()}）")
    for nm, v in (("單張亮點 z", z1), ("跨畫面平均 z", zmean), ("跨畫面最小 z", zmx)):
        v = np.array(v)
        parts = []
        for g in ("G01", "G02", "G03", "G04"):
            k = grp == g
            if k.sum() and 0 < ys[k].sum() < k.sum():
                parts.append(f"{g} {roc_auc_score(ys[k], v[k]):.3f}")
        print(f"  {nm:10s} 全部 AUC {roc_auc_score(ys, v):.3f}  " + "  ".join(parts))


if __name__ == "__main__":
    main()
