# -*- coding: utf-8 -*-
"""無標註檢查：用某個分數挑出的熱斑候選，在相鄰畫面同一片是否也被挑中（真熱斑應該一致，反光、雜訊通常不會）。

    python tools/color_blob_consistency.py
需要先跑 tools/color_blob.py test（outputs/color_blob/test_modules.csv）。
"""
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frame_vote import neighbours  # noqa: E402
from frame_vote_check import poly  # noqa: E402
from frame_consistency import iou, warp_poly  # noqa: E402

SUB = r"D:\project\submissions\v6_demote_both.json"


def main():
    with open(SUB, encoding="utf-8") as f:
        sub = json.load(f)
    rows = list(csv.DictReader(open("outputs/color_blob/test_modules.csv", encoding="utf-8")))
    feat = defaultdict(dict)
    for r in rows:
        feat[r["stem"]][int(r["i"])] = r
    nb = neighbours("data/test/IR/image")
    # 模組對應：(stem,i) -> [(stem2,j)]
    match = defaultdict(list)
    for a, lst in nb.items():
        objs = sub.get(f"test/IR/image/{a}.jpg", [])
        for b, H in lst:
            objs_b = sub.get(f"test/IR/image/{b}.jpg", [])
            pb = [poly(q["points"]) for q in objs_b]
            for i, o in enumerate(objs):
                w = warp_poly(poly(o["points"]), H)
                best, bj = 0.0, -1
                for j, q in enumerate(pb):
                    v = iou(w, q)
                    if v > best:
                        best, bj = v, j
                if best >= 0.5:
                    match[(a, i)].append((b, bj))
    keys = [(r["stem"], int(r["i"])) for r in rows]
    print(f"有相鄰畫面對應的模組 {sum(k in match for k in keys)} / {len(keys)}")

    def check(name, sel):
        sel = set(sel)
        hit = tot = 0
        for k in sel:
            for m in match.get(k, []):
                tot += 1
                hit += m in sel
        rate = len(sel) / len(keys)
        print(f"  {name:28s} 挑 {len(sel):5d} 片（{rate:.1%}）  相鄰畫面也被挑中 {hit}/{tot} = {hit / max(tot, 1):.2f}"
              f"  （隨機預期 {rate:.2f}，倍數 {hit / max(tot, 1) / max(rate, 1e-9):.1f}）")

    check("v6 熱斑", [k for k, r in zip(keys, rows) if r["label"] == "hotspot"])
    def num(name):
        return np.array([float(r[name]) if r.get(name) not in (None, "", "nan") else np.nan for r in rows])

    def pct(x):
        x = np.where(np.isnan(x), np.nanmin(x), x)
        return x.argsort().argsort() / len(x)

    scores = {}
    for fname in ("peak", "white_k", "wpeak"):
        if fname in rows[0]:
            scores[fname] = num(fname)
    if "wpeak_k" in rows[0]:
        scores["mean(wpeak,wpeak_k)"] = (pct(num("wpeak")) + pct(num("wpeak_k"))) / 2
        scores["max(peak,white_k) v19"] = np.maximum(pct(num("peak")), pct(num("white_k")))
    for fname, x in scores.items():
        for n in (300, 600, 1000, 1500):
            thr = np.nanpercentile(x, 100 * (1 - n / len(x)))
            check(f"{fname} 前 {n}（≥{thr:.2f}）", [k for k, v in zip(keys, x) if v >= thr])


if __name__ == "__main__":
    main()
