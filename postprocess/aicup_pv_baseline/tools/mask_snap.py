# -*- coding: utf-8 -*-
"""後處理：把正矩形預測框貼齊模組真正的四邊形（利用去識別化的黑底）。

    python tools/mask_snap.py --sub submission.json --test-root data/test --out submission_snap.json

依據：影像在標註多邊形以外一律填黑，非黑區域就是模組的聯集；99% 的標註是帶透視的四邊形，
正矩形框會多框到黑底或鄰近模組。做法（每個框各自處理）：
  1. 取框內（略為放大 --pad）的非黑像素，保留與框中心重疊最多的連通區塊；
  2. 區塊面積至少要有框的 --min-fill，否則保留原框；
  3. 區塊的凸包用 approxPolyDP 簡化成 4 點，簡化不成 4 點時用最小外接旋轉矩形；
  4. 新多邊形與原框的 IoU 低於 --min-iou 時保留原框（避免貼到旁邊的模組）。
相鄰模組緊貼時非黑區域會連在一起，此時第 4 步通常會保留原框。
"""
import argparse
import collections
import json
import os

import cv2
import numpy as np

FG = 14


def box(points):
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def snap(mask, b, pad, min_fill, min_iou):
    H, W = mask.shape
    w, h = b[2] - b[0], b[3] - b[1]
    x0, y0 = max(0, int(b[0] - pad * w)), max(0, int(b[1] - pad * h))
    x1, y1 = min(W, int(np.ceil(b[2] + pad * w))), min(H, int(np.ceil(b[3] + pad * h)))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    sub = mask[y0:y1, x0:x1].astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(sub, connectivity=4)
    if n < 2:
        return None
    inner = lab[max(0, int(b[1]) - y0):int(b[3]) - y0, max(0, int(b[0]) - x0):int(b[2]) - x0]
    counts = np.bincount(inner.ravel(), minlength=n)
    counts[0] = 0
    k = int(counts.argmax())
    if counts[k] < min_fill * w * h:
        return None
    ys, xs = np.nonzero(lab == k)
    pts = np.stack([xs + x0, ys + y0], 1).astype(np.float32)
    hull = cv2.convexHull(pts)
    quad = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True).reshape(-1, 2)
    if len(quad) != 4:
        quad = cv2.boxPoints(cv2.minAreaRect(hull))
    poly = np.zeros((H, W), np.uint8)
    cv2.fillPoly(poly, [np.round(quad).astype(np.int32)], 1)
    rect = np.zeros((H, W), np.uint8)
    rect[int(b[1]):int(np.ceil(b[3])), int(b[0]):int(np.ceil(b[2]))] = 1
    inter = np.logical_and(poly, rect).sum()
    union = np.logical_or(poly, rect).sum()
    if union == 0 or inter / union < min_iou:
        return None
    return [[float(x), float(y)] for x, y in quad]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--test-root", required=True, help="含 EO/image、IR/image（IR 用原圖即可，只看是否為黑底）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pad", type=float, default=0.08)
    ap.add_argument("--min-fill", type=float, default=0.5)
    ap.add_argument("--min-iou", type=float, default=0.6)
    args = ap.parse_args()
    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    n = collections.Counter()
    for key, objs in sub.items():
        mod = "IR" if "/IR/" in key else "EO"
        im = cv2.imdecode(np.fromfile(os.path.join(args.test_root, mod, "image", os.path.basename(key)), np.uint8), cv2.IMREAD_COLOR)
        mask = im.max(2) > FG
        for o in objs:
            q = snap(mask, box(o["points"]), args.pad, args.min_fill, args.min_iou)
            n[(mod, o["label"], q is not None)] += 1
            if q is not None:
                o["points"] = q
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False, allow_nan=False)
    for (mod, lab) in sorted({(m, l) for m, l, _ in n}):
        a, b = n[(mod, lab, True)], n[(mod, lab, False)]
        print("{} {:<12} 貼齊 {:6d} / {:6d}（{:.0%}）".format(mod, lab, a, a + b, a / max(a + b, 1)))


if __name__ == "__main__":
    main()
