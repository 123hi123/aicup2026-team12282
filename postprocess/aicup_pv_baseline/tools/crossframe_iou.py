# -*- coding: utf-8 -*-
"""不需標準答案的框品質檢查：同一片模組在相鄰畫面中的框，經單應性對過去後應重合得更好。

    python tools/crossframe_iou.py --root data/test --subs a.json b.json [--mod EO]

對每張影像 a、每個相鄰畫面 b（eo_crack_vote.neighbours：ORB + RANSAC 單應性），a 的每個框投影到 b，
與 b 中 IoU 最大的框配對（IoU ≥ 0.5 才算），統計平均 IoU。兩份檔案用同一組單應性，所以比較是公平的。
單應性快取在 outputs/crossframe/nb_<root>_<mod>.pkl。
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eo_crack_vote import neighbours  # noqa: E402
from frame_consistency import iou, warp_poly  # noqa: E402
from frame_vote_check import poly  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/test")
    ap.add_argument("--subs", nargs="+", required=True)
    ap.add_argument("--mod", default="EO")
    ap.add_argument("--prefix", default=None, help="提交檔 key 的前綴，預設 test/<mod>/image")
    a = ap.parse_args()
    d = f"{a.root}/{a.mod}/image"
    prefix = a.prefix or f"test/{a.mod}/image"
    subs = [json.load(open(p, encoding="utf-8")) for p in a.subs]
    stems = sorted(os.path.basename(k)[:-4] for k in subs[0] if k.startswith(prefix))
    os.makedirs("outputs/crossframe", exist_ok=True)
    cache = f"outputs/crossframe/nb_{os.path.basename(a.root)}_{a.mod}_{len(stems)}.pkl"
    if os.path.exists(cache):
        nb = pickle.load(open(cache, "rb"))
    else:
        nb = neighbours(d, stems)
        pickle.dump(nb, open(cache, "wb"))
    for path, sub in zip(a.subs, subs):
        P = {s: [poly(o["points"]) for o in sub.get(f"{prefix}/{s}.jpg", []) if o["label"] == "solar_panel"] for s in stems}
        vals = []
        for s in stems:
            for t, H in nb[s]:
                for p in P[s]:
                    w = warp_poly(p, H)
                    best = max((iou(w, q) for q in P[t]), default=0.0)
                    if best >= 0.5:
                        vals.append(best)
        v = np.array(vals)
        print(f"{os.path.basename(path)} {a.mod}: 配對 {len(v)}，平均 IoU {v.mean():.4f}，中位數 {np.median(v):.4f}")


if __name__ == "__main__":
    main()
