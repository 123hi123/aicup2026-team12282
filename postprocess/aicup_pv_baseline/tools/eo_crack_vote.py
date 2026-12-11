# -*- coding: utf-8 -*-
"""EO 相鄰畫面補裂紋：同一片模組在相鄰 EO 畫面被判成 crack 的票數多於 solar_panel → 改成 crack（只補不刪，框座標不動）。

    python tools/eo_crack_vote.py --sub in.json --out out.json [--check-train]

--check-train：先在訓練集確認「同一片模組跨 EO 畫面的 crack 標籤一致率」（用官方標註）。
相鄰畫面：EO 縮成 1/2 後，縮圖相關前 6 名 + ORB/RANSAC 單應性（內點 >= 40）。
"""
import argparse
import collections
import copy
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frame_consistency import iou, thumb, warp_poly  # noqa: E402
from frame_vote_check import poly  # noqa: E402

K, MIN_INL, SC = 6, 40, 0.5


def neighbours(d, stems):
    imgs = {}
    for s in stems:
        g = cv2.imdecode(np.fromfile(os.path.join(d, s + ".jpg"), np.uint8), cv2.IMREAD_GRAYSCALE)
        imgs[s] = cv2.resize(g, None, fx=SC, fy=SC, interpolation=cv2.INTER_AREA)
    T = np.stack([thumb(imgs[s]) for s in stems])
    C = T @ T.T
    np.fill_diagonal(C, -1)
    orb = cv2.ORB_create(2000)
    kp = {s: orb.detectAndCompute(imgs[s], None) for s in stems}
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    S = np.diag([SC, SC, 1.0])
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
                nb[a].append((b, np.linalg.inv(S) @ H @ S))  # 換回原尺寸座標
    return nb


def match_label(o, H, objs_b):
    w = warp_poly(poly(o["points"]), H)
    best, q_best = 0.0, None
    for q in objs_b:
        v = iou(w, poly(q["points"]))
        if v > best:
            best, q_best = v, q
    return q_best if best >= 0.5 else None


def check_train():
    d = "data/train/EO/image"
    stems = sorted(f[:-5] for f in os.listdir("data/train/EO/label"))
    lab = {}
    for s in stems:
        with open(f"data/train/EO/label/{s}.json", encoding="utf-8") as f:
            lab[s] = [x for x in json.load(f)["shapes"] if x["label"] in ("solar_panel", "crack") and len(x["points"]) >= 3]
    nb = neighbours(d, stems)
    c = collections.Counter()
    for a in stems:
        for o in lab[a]:
            for b, H in nb[a]:
                q = match_label(o, H, lab[b])
                if q is not None:
                    c[(o["label"], q["label"])] += 1
    for k in ("crack", "solar_panel"):
        tot = c[(k, "crack")] + c[(k, "solar_panel")]
        if tot:
            print(f"訓練集 EO：{k} 在相鄰畫面同一片也是 {k} 的比例 {c[(k, k)]}/{tot} = {c[(k, k)] / tot:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub")
    ap.add_argument("--out")
    ap.add_argument("--check-train", action="store_true")
    a = ap.parse_args()
    if a.check_train:
        check_train()
        if not a.sub:
            return
    with open(a.sub, encoding="utf-8") as f:
        sub = json.load(f)
    key_of = {os.path.basename(k)[:-4]: k for k in sub if "/EO/" in k}
    stems = sorted(key_of)
    nb = neighbours("data/test/EO/image", stems)
    out = copy.deepcopy(sub)
    n = 0
    reason_default = None
    for a_ in stems:
        objs = sub[key_of[a_]]
        for i, o in enumerate(objs):
            if o["label"] != "solar_panel":
                continue
            crack, panel, reason = 0, 0, None
            for b, H in nb[a_]:
                q = match_label(o, H, sub[key_of[b]])
                if q is None:
                    continue
                if q["label"] == "crack":
                    crack += 1
                    reason = reason or q.get("reason")
                else:
                    panel += 1
            if crack > panel and reason:
                out[key_of[a_]][i] = {"label": "crack", "points": o["points"], "reason": reason}
                n += 1
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, allow_nan=False)
    total = sum(o["label"] == "crack" for k, v in out.items() for o in v)
    print(f"EO 有相鄰畫面 {sum(bool(v) for v in nb.values())}/{len(stems)} 張；面板改成裂紋 {n}；裂紋總數 {total} → {a.out}")


if __name__ == "__main__":
    main()
