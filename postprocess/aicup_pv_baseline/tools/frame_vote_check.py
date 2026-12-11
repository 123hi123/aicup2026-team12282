# -*- coding: utf-8 -*-
"""檢查一份提交檔在測試集彩色 IR 的相鄰畫面之間，熱斑預測是否一致（不改檔，只統計）。

    python tools/frame_vote_check.py --sub D:/project/submissions/v6_demote_both.json
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from shapely.geometry import Polygon, box

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frame_consistency import K, MIN_INL, iou, load_img, thumb, warp_poly  # noqa: E402


def poly(points):
    if len(points) == 2:
        (x0, y0), (x1, y1) = points
        return box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    p = Polygon(points)
    return p if p.is_valid else p.buffer(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--root", default="data/test")
    args = ap.parse_args()
    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    key_of = {os.path.basename(k)[:-4]: k for k in sub if "/IR/" in k}
    d = os.path.join(args.root, "IR", "image")
    stems = []
    for f in sorted(os.listdir(d)):
        px = cv2.imdecode(np.fromfile(os.path.join(d, f), np.uint8), cv2.IMREAD_COLOR).astype(np.int16)
        if float((px.max(2) - px.min(2)).mean()) > 2.0:
            stems.append(f[:-4])
    imgs = {s: load_img(os.path.join(d, s + ".jpg")) for s in stems}
    T = np.stack([thumb(imgs[s]) for s in stems])
    C = T @ T.T
    np.fill_diagonal(C, -1)
    orb = cv2.ORB_create(1500)
    kp = {s: orb.detectAndCompute(imgs[s], None) for s in stems}
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    nb = {s: [] for s in stems}
    for i, a in enumerate(stems):
        for j in np.argsort(-C[i])[:K]:
            b = stems[j]
            (ka, da), (kb, db) = kp[a], kp[b]
            if da is None or db is None:
                continue
            m = bf.match(da, db)
            if len(m) < MIN_INL:
                continue
            H, inl = cv2.findHomography(np.float32([ka[x.queryIdx].pt for x in m]),
                                        np.float32([kb[x.trainIdx].pt for x in m]), cv2.RANSAC, 4.0)
            if H is not None and inl.sum() >= MIN_INL:
                nb[a].append((b, H))
    stat = {"相鄰畫面也是熱斑": 0, "相鄰畫面是正常面板": 0, "相鄰畫面沒有框": 0}
    per_hot = []
    for a in stems:
        objs = sub.get(key_of.get(a, ""), [])
        for o in objs:
            if o["label"] != "hotspot":
                continue
            p = poly(o["points"])
            votes = []
            for b, H in nb[a]:
                w = warp_poly(p, H)
                best, lab = 0.0, None
                for q in sub.get(key_of.get(b, ""), []):
                    v = iou(w, poly(q["points"]))
                    if v > best:
                        best, lab = v, q["label"]
                if best < 0.5:
                    stat["相鄰畫面沒有框"] += 1; votes.append("none")
                elif lab == "hotspot":
                    stat["相鄰畫面也是熱斑"] += 1; votes.append("hot")
                else:
                    stat["相鄰畫面是正常面板"] += 1; votes.append("panel")
            per_hot.append(votes)
    n = len(per_hot)
    print(f"彩色圖 {len(stems)} 張；有相鄰畫面 {sum(bool(v) for v in nb.values())} 張；熱斑預測 {n} 個")
    print("逐對比較：", stat)
    no_nb = sum(not v for v in per_hot)
    conf = sum(("hot" in v) for v in per_hot)
    lone = sum(bool(v) and "hot" not in v and "panel" in v for v in per_hot)
    print(f"至少一個相鄰畫面也判熱斑 {conf}；相鄰畫面都判正常（孤立）{lone}；沒有相鄰畫面 {no_nb}")
    miss = 0
    for a in stems:
        for o in sub.get(key_of.get(a, ""), []):
            if o["label"] != "solar_panel":
                continue
            p = poly(o["points"])
            for b, H in nb[a]:
                w = warp_poly(p, H)
                if any(q["label"] == "hotspot" and iou(w, poly(q["points"])) >= 0.5 for q in sub.get(key_of.get(b, ""), [])):
                    miss += 1
                    break
    print(f"正常面板但相鄰畫面同一片判熱斑（可能漏抓）{miss}")


if __name__ == "__main__":
    main()
