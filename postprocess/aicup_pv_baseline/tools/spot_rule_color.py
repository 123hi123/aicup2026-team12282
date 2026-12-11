# -*- coding: utf-8 -*-
"""亮點規則（彩色版）：在 detections.json 上把末端亮點明顯偏亮的 solar_panel 改成 hotspot，灰階與彩色 IR 用不同門檻。

    python tools/spot_rule_color.py --dets outputs/v3_palette_match/work/detections.json \
        --spot-ir outputs/v2_palette/test/IR/image --orig-ir data/test/IR/image --out outputs/v4/work/detections.json

與 spot_rule.py 的差別：
  1. 亮點 z 值在 --spot-ir 的影像上計算：灰階影像原樣，彩色影像是「配色表反查、未做亮度對齊」的版本
     （亮度對齊會把熱斑的 z 值壓到約 1，見 color_exp2 的檢查）；
  2. 彩色影像的 z 值被壓縮（模擬上色驗證集：熱斑 z 中位數由 2.9 降到約 2.0），所以用較低的 --thr-color；
  3. 改的是 detections.json，reason 之後交給 pipeline 的 submit 由成因模型產生，不用固定句子。
"""
import argparse
import collections
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ir_preprocess_view import is_color, read  # noqa: E402
from spot_rule import spot_z  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dets", required=True)
    ap.add_argument("--spot-ir", required=True, help="計算亮點用的 IR 影像（彩色已用配色表反查）")
    ap.add_argument("--orig-ir", required=True, help="原始測試 IR，用來判斷哪些是彩色")
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr-gray", type=float, default=4.0)
    ap.add_argument("--thr-color", type=float, default=2.0)
    args = ap.parse_args()
    with open(args.dets, encoding="utf-8") as f:
        dets = json.load(f)
    n = collections.Counter()
    for key, v in dets.items():
        if "/IR/" not in key:
            continue
        name = os.path.basename(key)
        color = is_color(read(os.path.join(args.orig_ir, name)))
        thr = args.thr_color if color else args.thr_gray
        img = cv2.imread(os.path.join(args.spot_ir, name), cv2.IMREAD_GRAYSCALE)
        for o, z in zip(v["objects"], spot_z(img, v["objects"])):
            if z is not None and z > thr and o["label"] == "solar_panel":
                o["label"] = "hotspot"
                n["彩色" if color else "灰階"] += 1
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(dets, f, ensure_ascii=False)
    print("灰階 z > {}、彩色 z > {}：改判為 hotspot {}".format(args.thr_gray, args.thr_color, dict(n) or "0"))


if __name__ == "__main__":
    main()
