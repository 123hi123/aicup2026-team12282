# -*- coding: utf-8 -*-
"""灰階訓練的熱斑分類器 → 彩色測試 IR（先用調色盤反查成灰階溫度），當「第二意見」。

    python tools/gray2color.py --sub D:\\project\\submissions\\v36.json

模型：gray_cls.py 的 ConvNeXt-Tiny（全部灰階訓練資料、3 個 seed），輸入 112×176 含周圍範圍的拉正模組。
彩色影像：ir_preprocess_view.palette_gray 反查調色盤索引 → 當灰階影像。
輸出 outputs/gray_cls/color_prob.csv（key, i, prob），只做預測，不改提交檔。
"""
import argparse
import csv
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gray_cls import OUT, crops_train, fit, log, predict  # noqa: E402
from ir_preprocess_view import estimate_palette, is_color, palette_gray, read  # noqa: E402
from train_color_cls import CH, CW, crop_matrix  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    sub = json.load(open(a.sub, encoding="utf-8"))
    paths = [p for p in sorted(glob.glob("data/test/IR/image/*.jpg")) if is_color(read(p))]
    pal = estimate_palette(paths)
    Xt, meta = [], []
    for p in paths:
        k = "test/IR/image/" + os.path.basename(p)
        objs = sub.get(k, [])
        if len(objs) < 4:
            continue
        g = palette_gray(read(p), pal)
        if g.dtype != np.uint8:
            g = np.clip(g, 0, 255).astype(np.uint8)
        for i, o in enumerate(objs):
            pts = np.asarray(o["points"], np.float32)
            if len(pts) != 4:
                pts = cv2.boxPoints(cv2.minAreaRect(pts)).astype(np.float32)
            Xt.append(cv2.warpPerspective(g, crop_matrix(pts), (CW, CH), flags=cv2.INTER_LINEAR))
            meta.append((k, i))
    Xt = np.stack(Xt)
    log(f"彩色測試模組 {len(Xt)}（{len(paths)} 張）")
    X, y, _ = crops_train()
    ps = []
    for s in range(a.seeds):
        net = fit(X, np.where(y == 1)[0], np.where(y == 0)[0], 100 + s)
        ps.append(predict(net, Xt, np.arange(len(Xt))))
        del net
    p = np.mean(ps, 0)
    with open(f"{OUT}/color_prob.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["key", "i", "prob"])
        for (k, i), v in zip(meta, p):
            w.writerow([k, i, f"{v:.6f}"])
    log(f"完成 → {OUT}/color_prob.csv")


if __name__ == "__main__":
    main()
