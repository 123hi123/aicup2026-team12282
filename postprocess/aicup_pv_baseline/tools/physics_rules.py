# -*- coding: utf-8 -*-
"""依兩條物理規則重新判斷 IR 模組是否為 hotspot（改的是 detections.json，reason 之後交給 pipeline 的 submit）：

    python tools/physics_rules.py --dets outputs/detections.json --orig-ir data/test/IR/image \
        --gray-ir outputs/test_IR_gray --out outputs/physics/work/detections.json

規則（灰階 IR）：模組是 hotspot ⇔
  (1) 接線盒亮點：spot_z > --thr 且是同圖 spot_z 最高的 --k 片之一；或
  (2) 子串條狀：模組內熱區占 15～50%、長寬比 ≥ 3、沿長軸貫穿 ≥ 80%、與模組長邊夾角 ≤ 10°
  其餘一律 solar_panel。參數由訓練集留一群組挑出（全部群組一起挑：t = 1.75、k = 1）。
彩色 IR：轉灰階後 spot_z 被壓縮，上面的門檻不適用；只做「排除」：hotspot 的 spot_z < --thr-color-demote 改回 solar_panel
（與 Public 上有效的 v6_demote_both 相同）。
"""
import argparse
import collections
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hotspot_shape import features, poly_mask  # noqa: E402
from ir_preprocess_view import is_color, read  # noqa: E402
from spot_rule import spot_z  # noqa: E402

MODULES = ("solar_panel", "hotspot")


def is_stripe(f):
    return 0.15 <= f["hot_frac"] <= 0.5 and f["elong"] >= 3 and f["span"] >= 0.8 and f["angle"] <= 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dets", required=True)
    ap.add_argument("--orig-ir", required=True)
    ap.add_argument("--gray-ir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=1.75)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--thr-color-demote", type=float, default=0.0)
    args = ap.parse_args()
    with open(args.dets, encoding="utf-8") as f:
        dets = json.load(f)
    n = collections.Counter()
    for key, v in dets.items():
        if "/IR/" not in key:
            continue
        name = os.path.basename(key)
        objs = v["objects"]
        img = cv2.imread(os.path.join(args.gray_ir, name), cv2.IMREAD_GRAYSCALE)
        zs = spot_z(img, objs)
        if is_color(read(os.path.join(args.orig_ir, name))):
            for o, z in zip(objs, zs):
                if o["label"] == "hotspot" and z is not None and z < args.thr_color_demote:
                    o["label"] = "solar_panel"
                    n["彩色：改回 solar_panel"] += 1
            continue
        idx = [i for i, o in enumerate(objs) if o["label"] in MODULES and zs[i] is not None]
        if len(idx) < 3:
            continue
        ref = np.zeros(img.shape, bool)
        for i in idx:
            if objs[i]["label"] == "solar_panel":
                ref |= poly_mask(objs[i]["points"], img.shape)
        if ref.sum() < 100:
            continue
        q1, med, q3, p99 = np.percentile(img[ref], [25, 50, 75, 99])
        iqr = max(q3 - q1, 1.0)
        order = sorted(idx, key=lambda i: -zs[i])
        top = set(order[:args.k])
        for i in idx:
            m = poly_mask(objs[i]["points"], img.shape)
            f, _ = features(img, m, med, iqr, p99, objs[i]["points"])
            hot = (zs[i] > args.thr and i in top) or is_stripe(f)
            new = "hotspot" if hot else "solar_panel"
            if new != objs[i]["label"]:
                n["灰階：{} → {}".format(objs[i]["label"], new)] += 1
                objs[i]["label"] = new
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(dets, f, ensure_ascii=False)
    print(dict(n))


if __name__ == "__main__":
    main()
