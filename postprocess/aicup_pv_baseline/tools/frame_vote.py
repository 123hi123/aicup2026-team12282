# -*- coding: utf-8 -*-
"""用相鄰畫面投票修正測試集彩色 IR 的熱斑標籤（全自動、不動框座標、不動灰階 IR 與 EO）。

    python tools/frame_vote.py --sub in.json --out out.json --mode drop      # 只排除孤立熱斑
    python tools/frame_vote.py --sub in.json --out out.json --mode both      # 排除孤立 + 補上多數畫面判熱斑的面板

訓練集同一片模組在相鄰畫面的標籤一致率 99.5%（熱斑）/ 100%（正常），所以預測應該跨畫面一致。
  drop：熱斑在所有相鄰畫面的同一片都被判成正常面板 → 改成 solar_panel
  both：另外，正常面板在相鄰畫面中判熱斑的票數 > 判正常的票數 → 改成 hotspot（reason 取相鄰畫面那個熱斑的）
"""
import argparse
import copy
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frame_consistency import K, MIN_INL, iou, load_img, thumb, warp_poly  # noqa: E402
from frame_vote_check import poly  # noqa: E402


def neighbours(d):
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
    return nb


def votes(o, a, nb, sub, key_of):
    p = poly(o["points"])
    hot, panel, reason = 0, 0, None
    for b, H in nb[a]:
        w = warp_poly(p, H)
        best, q_best = 0.0, None
        for q in sub.get(key_of.get(b, ""), []):
            v = iou(w, poly(q["points"]))
            if v > best:
                best, q_best = v, q
        if best < 0.5:
            continue
        if q_best["label"] == "hotspot":
            hot += 1
            reason = reason or q_best.get("reason")
        else:
            panel += 1
    return hot, panel, reason


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=("drop", "both", "add"), default="drop")
    ap.add_argument("--root", default="data/test")
    args = ap.parse_args()
    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    key_of = {os.path.basename(k)[:-4]: k for k in sub if "/IR/" in k}
    nb = neighbours(os.path.join(args.root, "IR", "image"))
    out = copy.deepcopy(sub)
    n_drop = n_add = 0
    for a in nb:
        k = key_of.get(a)
        if not k or not nb[a]:
            continue
        for i, o in enumerate(sub[k]):
            hot, panel, reason = votes(o, a, nb, sub, key_of)
            if args.mode != "add" and o["label"] == "hotspot" and hot == 0 and panel > 0:
                out[k][i] = {"label": "solar_panel", "points": o["points"]}
                n_drop += 1
            elif args.mode in ("both", "add") and o["label"] == "solar_panel" and hot > panel and reason:
                out[k][i] = {"label": "hotspot", "points": o["points"], "reason": reason}
                n_add += 1
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, allow_nan=False)
    print(f"孤立熱斑改成面板 {n_drop}；面板改成熱斑 {n_add} → {args.out}")


if __name__ == "__main__":
    main()
