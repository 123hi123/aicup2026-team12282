# -*- coding: utf-8 -*-
"""後處理：把蓋住好幾片模組的 hotspot 大框，換成框內「末端亮點最亮」的那一片模組。

    python tools/split_big_hotspots.py --sub submission.json --ir-dir outputs/test_IR_gray --out submission_split.json

依據：訓練集的 hotspot 標註都是一整片模組（面積 ÷ 同圖面板中位數：中位數 1.00，超過 1.6 倍的只有 4%）；
一個框蓋住 n 片同樣大小的模組時，與每片的 IoU 最多 1/n，達不到配對門檻 0.5。
做法：hotspot 框面積超過 --ratio 倍同圖 solar_panel 中位數時，找出框內的 solar_panel（面積一半以上在框內），
用亮點 z 值（spot_rule.py）挑最亮的一片改成 hotspot、沿用大框的 reason，再刪掉大框；框內沒有 solar_panel 就不動。
"""
import argparse
import collections
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spot_rule import spot_z  # noqa: E402


def box(points):
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter(a, b):
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--ir-dir", required=True, help="IR 灰階影像（測試集用 ir-norm 的輸出）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ratio", type=float, default=1.6)
    args = ap.parse_args()
    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    n = collections.Counter()
    for key, objs in sub.items():
        if "/IR/" not in key:
            continue
        pan = [area(box(o["points"])) for o in objs if o["label"] == "solar_panel"]
        if len(pan) < 3:
            continue
        med = float(np.median(pan))
        big = [i for i, o in enumerate(objs) if o["label"] == "hotspot" and area(box(o["points"])) > args.ratio * med]
        if not big:
            continue
        img = cv2.imread(os.path.join(args.ir_dir, os.path.basename(key)), cv2.IMREAD_GRAYSCALE)
        zs = spot_z(img, objs)
        drop = set()
        for i in big:
            n["大框"] += 1
            hb = box(objs[i]["points"])
            inside = [j for j, o in enumerate(objs) if o["label"] == "solar_panel" and zs[j] is not None
                      and inter(box(o["points"]), hb) >= 0.5 * area(box(o["points"]))]
            if not inside:
                n["框內沒有面板，不動"] += 1
                continue
            j = max(inside, key=lambda k: zs[k])
            objs[j]["label"], objs[j]["reason"] = "hotspot", objs[i].get("reason")
            drop.add(i)
            n["換成最亮的一片"] += 1
        sub[key] = [o for k, o in enumerate(objs) if k not in drop]
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False, allow_nan=False)
    print("面積 > {} 倍面板中位數：{}".format(args.ratio, dict(n) or "沒有大框"))


if __name__ == "__main__":
    main()
