# -*- coding: utf-8 -*-
"""跨畫面追蹤：把同一片實體模組在所有連拍偽彩色畫面中串成一條軌跡，用整條軌跡的平均分數決定熱或不熱。

    python tools/track_smooth.py --sub v6.json --csv outputs/color_blob/test_modules.csv --out outputs/track/test_track.csv

模組對應：相鄰畫面（frame_vote.neighbours：縮圖相關前 6 名 + ORB/RANSAC 單應性，內點 ≥ 40）之間，
          框用單應性轉過去，最佳 IoU ≥ 0.5 且「互為最佳」才連線；只有單向時要求 IoU ≥ 0.6。
軌跡：連線用 union-find 串起來；軌跡長度上限 40（防止錯連成大串，超過的軌跡不平滑）。
分數：每片模組的 v20 union 分數（max(pct peak, pct mean(pct wpeak, pct wpeak_k))），軌跡內取平均 → tscore。
"""
import argparse
import collections
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frame_consistency import iou, warp_poly  # noqa: E402
from frame_vote import neighbours  # noqa: E402
from frame_vote_check import poly  # noqa: E402

MAX_TRACK = 40


def pct(x):
    x = np.where(np.isnan(x), -np.inf, x)
    return x.argsort().argsort() / len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default=r"D:\project\submissions\v6_demote_both.json")
    ap.add_argument("--csv", default="outputs/color_blob/test_modules.csv")
    ap.add_argument("--out", default="outputs/track/test_track.csv")
    a = ap.parse_args()
    with open(a.sub, encoding="utf-8") as f:
        sub = json.load(f)
    rows = list(csv.DictReader(open(a.csv, encoding="utf-8")))
    num = lambda k: np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in rows])  # noqa: E731
    u = np.maximum(pct(num("peak")), pct((pct(num("wpeak")) + pct(num("wpeak_k"))) / 2))
    key = {(r["stem"], int(r["i"])): n for n, r in enumerate(rows)}

    nb = neighbours("data/test/IR/image")
    polys = {s: [poly(o["points"]) for o in sub.get(f"test/IR/image/{s}.jpg", [])] for s in nb}
    best = {}  # (a, b) -> {i: (j, iou)}
    for s, lst in nb.items():
        for t, H in lst:
            m = {}
            for i, p in enumerate(polys[s]):
                w = warp_poly(p, H)
                bv, bj = 0.0, -1
                for j, q in enumerate(polys[t]):
                    v = iou(w, q)
                    if v > bv:
                        bv, bj = v, j
                if bv >= 0.5:
                    m[i] = (bj, bv)
            best[(s, t)] = m

    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    n_edge = 0
    for (s, t), m in best.items():
        rev = best.get((t, s))
        for i, (j, v) in m.items():
            if rev is not None:
                if rev.get(j, (None,))[0] != i:
                    continue
            elif v < 0.6:
                continue
            if (s, i) in key and (t, j) in key:
                parent[find((s, i))] = find((t, j))
                n_edge += 1
    tracks = collections.defaultdict(list)
    for k in key:
        tracks[find(k)].append(k)
    sizes = np.array([len(v) for v in tracks.values()])
    print(f"連線 {n_edge}；軌跡 {len(tracks)}；長度 1 的 {np.sum(sizes == 1)}，2–5 的 {np.sum((sizes >= 2) & (sizes <= 5))}，"
          f"6–40 的 {np.sum((sizes > 5) & (sizes <= MAX_TRACK))}，>40（不平滑）{np.sum(sizes > MAX_TRACK)}")

    ts = u.copy()
    tid = np.full(len(rows), -1)
    for t_i, members in enumerate(tracks.values()):
        idx = [key[k] for k in members]
        tid[idx] = t_i
        if 1 < len(idx) <= MAX_TRACK:
            ts[idx] = np.mean(u[idx])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for r, a1, a2, t in zip(rows, u, ts, tid):
        r["union"], r["tscore"], r["track"] = float(a1), float(a2), int(t)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    N = 993
    o1, o2 = set(np.argsort(-u)[:N].tolist()), set(np.argsort(-ts)[:N].tolist())
    print(f"前 {N}：原分數與軌跡分數重疊 {len(o1 & o2)}，只在軌跡 {len(o2 - o1)}，只在原 {len(o1 - o2)} → {a.out}")


if __name__ == "__main__":
    main()
