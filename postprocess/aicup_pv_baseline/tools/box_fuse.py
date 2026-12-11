# -*- coding: utf-8 -*-
"""模組框角點融合：提交檔中的框，與 OBB 偵測器同一片模組的框（IoU >= 0.5）做角點加權平均；標籤與 reason 不變。

    python tools/box_fuse.py --sub v29.json --pred outputs/eo_obb_all/test_preds.json --mod EO --w 0.85 --out v31.json

驗證（EO，G01/G03）：baseline 面板 F1 0.876、OBB 單獨 0.837、融合 w=0.7 -> 0.904、w=0.85 -> 0.907、w=1.0 -> 0.908。
沒有對到 OBB 框的模組保留原框（OBB 單獨使用會漏框，分數較低）。
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
from shapely.geometry import Polygon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cell_grid import order_quad  # noqa: E402


def poly(points):
    p = Polygon(order_quad(points))
    return p if p.is_valid else p.buffer(0)


def iou(a, b):
    i = a.intersection(b).area
    u = a.area + b.area - i
    return i / u if u > 0 else 0.0


def align(q, r):
    best = None
    for s in range(4):
        rr = np.roll(r, -s, 0)
        d = np.linalg.norm(q - rr, axis=1).sum()
        if best is None or d < best[0]:
            best = (d, rr)
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--mod", choices=("EO", "IR"), required=True)
    ap.add_argument("--w", type=float, default=0.85)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sub = json.load(open(a.sub, encoding="utf-8"))
    pred = json.load(open(a.pred, encoding="utf-8"))
    n = collections.Counter()
    for k, objs in sub.items():
        if f"/{a.mod}/" not in k:
            continue
        cand = [(poly(c["points"]), c) for c in pred.get(k, []) if c.get("conf", 1) >= a.conf and len(c["points"]) >= 3]
        for i, o in enumerate(objs):
            q = order_quad(o["points"]).astype(float)
            po = Polygon(q)
            best, bv = None, 0.0
            for pc, c in cand:
                v = iou(po, pc)
                if v > bv:
                    best, bv = c, v
            if best is None or bv < 0.5:
                n["沒對到，保留原框"] += 1
                continue
            r = align(q, order_quad(best["points"]).astype(float))
            pts = (1 - a.w) * q + a.w * r
            objs[i] = dict(o, points=[[float(x), float(y)] for x, y in pts])
            n["角點融合"] += 1
    json.dump(sub, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, allow_nan=False)
    print(dict(n), "→", a.out)


if __name__ == "__main__":
    main()
