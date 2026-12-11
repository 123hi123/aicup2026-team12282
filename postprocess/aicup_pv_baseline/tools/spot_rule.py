# -*- coding: utf-8 -*-
"""IR 後處理：模組末端亮點（接線盒附近）明顯比同張影像其他模組亮時，把它改判為 hotspot。

    python tools/spot_rule.py --sub outputs/submission.json --ir-dir outputs/test_IR_gray --out outputs/submission_spot.json

規則來自隊員的現場經驗：熱斑模組的末端亮點會比旁邊正常模組的亮點亮。
每片模組取多邊形內最亮 0.5% 的亮度（P99.5），在同一張影像所有模組間算穩健 z 值（中位數、MAD）；
z > --thr 的 solar_panel 改成 hotspot。訓練集上（用標註框）熱斑對正常的 AUC 為 0.944。

改判的模組沒有經過成因模型，reason 用規則補：同編號 EO 有 crack →「模組板破裂」類最常見的訓練句，
否則 →「隱裂或電性異常」類最常見的訓練句（與 4-6 的純規則 baseline 相同的判斷）。
"""
import argparse
import collections
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reason"))
from common import approx_group, load_labelme  # noqa: E402

MODULES = ("solar_panel", "hotspot")
MIN_PIXELS = 30


def poly_mask(points, shape):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(points, np.float32)).astype(np.int32)], 1)
    return m.astype(bool)


def spot_z(img, objs):
    """每個物件的亮點 z 值（不是模組或像素太少的給 None）"""
    spot = []
    for o in objs:
        m = poly_mask(o["points"], img.shape) if o["label"] in MODULES else None
        spot.append(np.percentile(img[m], 99.5) if m is not None and m.sum() >= MIN_PIXELS else np.nan)
    spot = np.array(spot, float)
    if np.sum(~np.isnan(spot)) < 3:
        return [None] * len(objs)
    med = np.nanmedian(spot)
    mad = max(np.nanmedian(np.abs(spot - med)) * 1.4826, 1.0)
    return [None if np.isnan(s) else (s - med) / mad for s in spot]


def common_reason(train_root, group):
    c = collections.Counter()
    for mod in ("EO", "IR"):
        d = os.path.join(train_root, mod, "label")
        for fn in os.listdir(d):
            for o in load_labelme(os.path.join(d, fn))[2]:
                if o["label"] == "hotspot" and o["reason"] and approx_group("hotspot", o["reason"]) == group:
                    c[o["reason"]] += 1
    return c.most_common(1)[0][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--ir-dir", required=True, help="IR 影像資料夾（測試集請用 ir-norm 轉好的灰階）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=3.0)
    ap.add_argument("--train-root", default="data/train")
    args = ap.parse_args()

    reason = {True: common_reason(args.train_root, "hotspot/模組板破裂"),
              False: common_reason(args.train_root, "hotspot/隱裂或電性異常")}
    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    n = collections.Counter()
    for key, objs in sub.items():
        if "/IR/" not in key:
            continue
        img = cv2.imread(os.path.join(args.ir_dir, os.path.basename(key)), cv2.IMREAD_GRAYSCALE)
        if img is None:
            sys.exit("讀不到 {}".format(os.path.join(args.ir_dir, os.path.basename(key))))
        eo_crack = any(o["label"] == "crack" for o in sub.get(key.replace("/IR/", "/EO/"), []))
        for o, z in zip(objs, spot_z(img, objs)):
            if z is not None and z > args.thr and o["label"] == "solar_panel":
                o["label"], o["reason"] = "hotspot", reason[eo_crack]
                n["改判為 hotspot"] += 1
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False, allow_nan=False)
    print("門檻 z > {}：{}；已寫入 {}".format(args.thr, dict(n) or "沒有改判", args.out))


if __name__ == "__main__":
    main()
