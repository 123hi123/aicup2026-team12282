# -*- coding: utf-8 -*-
"""跨模態：提交檔中 EO 的 crack，在同名 IR 的同一片模組改成 hotspot（自動對齊，不動框座標）。

    python tools/crack_to_hotspot.py --sub in.json --out out.json [--dry]

依據：訓練集 G04 的 IR 熱斑有 93.8% 在 EO 同一片是裂紋（tools/eo_ir_crack_link.py）。
規則：EO crack 多邊形 → 轉到 IR（對齊矩陣的反矩陣），與 IR 某框 IoU >= 0.5：
      該框是 solar_panel → 改成 hotspot，reason 用固定句；已是 hotspot → 不動。
對齊品質不足（IR 框轉到 EO 後與 EO 框 IoU 中位數 < 0.5）的影像跳過。
"""
import argparse
import collections
import json
import os
import sys

import cv2
import numpy as np
from shapely.geometry import Polygon, box

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eo_ir_align import align, read, warp_pts  # noqa: E402

REASON = "模組破裂造成局部電阻上升，該處溫度異常升高形成熱斑。"


def poly(points):
    if len(points) == 2:
        (x0, y0), (x1, y1) = points
        return box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    p = Polygon(points)
    return p if p.is_valid else p.buffer(0)


def corners(points):
    if len(points) == 2:
        (x0, y0), (x1, y1) = points
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    return points


def iou(a, b):
    i = a.intersection(b).area
    u = a.area + b.area - i
    return i / u if u > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--out")
    ap.add_argument("--root", default="data/test")
    ap.add_argument("--reason", default=REASON)
    args = ap.parse_args()
    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    eo_key = {os.path.basename(k)[:-4]: k for k in sub if "/EO/" in k}
    ir_key = {os.path.basename(k)[:-4]: k for k in sub if "/IR/" in k}
    n = collections.Counter()
    for s, ek in eo_key.items():
        cracks = [o for o in sub[ek] if o["label"] == "crack"]
        if not cracks or s not in ir_key:
            continue
        n["有裂紋的 EO 影像"] += 1
        eo = read(os.path.join(args.root, "EO", "image", s + ".jpg"))
        irc = read(os.path.join(args.root, "IR", "image", s + ".jpg"))
        color = float((irc.astype(np.int16).max(2) - irc.astype(np.int16).min(2)).mean()) > 2.0
        cc, A, kind = align(eo, cv2.cvtColor(irc, cv2.COLOR_BGR2GRAY))
        if A is None:
            n["對齊失敗"] += 1
            continue
        irs = sub[ir_key[s]]
        eops = [poly(o["points"]) for o in sub[ek]]
        q = [max((iou(poly(warp_pts(corners(o["points"]), A).tolist()), e) for e in eops), default=0) for o in irs]
        if not q or float(np.median(q)) < 0.5:
            n["對齊不良，跳過"] += 1
            continue
        Ainv = np.linalg.inv(A)
        for c in cracks:
            cp = poly(warp_pts(corners(c["points"]), Ainv).tolist())
            best, bi = 0.0, None
            for i, o in enumerate(irs):
                v = iou(cp, poly(o["points"]))
                if v > best:
                    best, bi = v, i
            if bi is None or best < 0.5:
                n["IR 找不到對應框"] += 1
            elif irs[bi]["label"] == "hotspot":
                n["IR 已經是熱斑" + ("（彩色）" if color else "（灰階）")] += 1
            else:
                irs[bi] = {"label": "hotspot", "points": irs[bi]["points"], "reason": args.reason}
                n["面板改成熱斑" + ("（彩色）" if color else "（灰階）")] += 1
    print(dict(n))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(sub, f, ensure_ascii=False, allow_nan=False)
        print("→", args.out)


if __name__ == "__main__":
    main()
