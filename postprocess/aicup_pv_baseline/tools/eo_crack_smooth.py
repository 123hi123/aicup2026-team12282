# -*- coding: utf-8 -*-
"""EO 裂紋分數跨畫面平均：同一片模組在相鄰畫面（互為最佳 IoU ≥ 0.5）的裂紋分數取平均，降低單張誤判雜訊。

    python tools/eo_crack_smooth.py      # 印出兩個模型平滑前後的前 150 名重疊數；寫 outputs/eo_cls/test_smooth.csv
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eo_crack_vote import neighbours  # noqa: E402
from frame_consistency import iou, warp_poly  # noqa: E402
from frame_vote_check import poly  # noqa: E402
import json  # noqa: E402

SUB = r"D:\project\submissions\v20.json"


def main():
    a = list(csv.DictReader(open("outputs/eo_cls/test_prob.csv", encoding="utf-8")))
    b = list(csv.DictReader(open("outputs/eo_cls/synthfinal/test_prob.csv", encoding="utf-8")))
    pa = np.array([float(r["prob"]) for r in a]); pb = np.array([float(r["prob"]) for r in b])
    idx = {(r["key"], int(r["i"])): n for n, r in enumerate(a)}
    sub = json.load(open(SUB, encoding="utf-8"))
    key_of = {os.path.basename(k)[:-4]: k for k in sub if "/EO/" in k}
    stems = sorted(key_of)
    nb = neighbours("data/test/EO/image", stems)
    polys = {s: [poly(o["points"]) for o in sub[key_of[s]]] for s in stems}
    best = {}
    for s in stems:
        for t, H in nb[s]:
            m = {}
            for i, p in enumerate(polys[s]):
                w = warp_poly(p, H)
                bv, bj = 0.0, -1
                for j, q in enumerate(polys[t]):
                    v = iou(w, q)
                    if v > bv:
                        bv, bj = v, j
                if bv >= 0.5:
                    m[i] = bj
            best[(s, t)] = m
    mates = [[] for _ in a]
    for (s, t), m in best.items():
        rev = best.get((t, s), {})
        for i, j in m.items():
            if rev.get(j) == i or not rev:
                u, v = idx.get((key_of[s], i)), idx.get((key_of[t], j))
                if u is not None and v is not None:
                    mates[u].append(v)
    pct = lambda x: x.argsort().argsort() / len(x)  # noqa: E731
    ra, rb = pct(pa), pct(pb)

    def smooth(r):
        return np.array([np.mean([r[n]] + [r[m] for m in mates[n]]) for n in range(len(r))])
    sa, sb = smooth(ra), smooth(rb)
    N = 150
    top = lambda x: set(np.argsort(-x)[:N].tolist())  # noqa: E731
    print(f"有相鄰畫面對應的模組 {sum(bool(m) for m in mates)}/{len(a)}")
    print(f"前 {N} 名兩模型重疊：平滑前 {len(top(ra) & top(rb))} → 平滑後 {len(top(sa) & top(sb))}")
    fused = (sa + sb) / 2
    with open("outputs/eo_cls/test_smooth.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["key", "i", "label", "smooth"])
        for r, v in zip(a, fused):
            w.writerow([r["key"], r["i"], r["label"], f"{v:.6f}"])


if __name__ == "__main__":
    main()
