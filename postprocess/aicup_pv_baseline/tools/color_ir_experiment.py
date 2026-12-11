# -*- coding: utf-8 -*-
"""對照實驗：測試集約 29% 的 IR 是偽彩色，訓練集全是灰階。把驗證集的灰階 IR 人工上色，再用不同方式轉回灰階，
比較偵測器在各版本上的熱斑分數，判斷問題出在「彩色轉灰階」本身，還是後續的「自動調光」。

    python tools/color_ir_experiment.py --val-root outputs/val_split/test --out outputs/color_exp

產生 outputs/color_exp/<版本>/test/{EO,IR}/image（EO 是原圖的硬連結），之後各自跑 pipeline 的 ir-norm detect dets submit。
版本：
  gray           原始灰階（對照組）
  color          INFERNO 上色後存 JPEG（品質 95），交給 pipeline 的 ir-norm 以 BT.601 亮度公式轉灰階（官方 baseline 做法）
  color_stretch  上色 → BT.601 → 前景內 P1～P99 線性拉伸到 0～255（模擬全圖自動亮度／對比）
  color_clahe    上色 → BT.601 → CLAHE（clip 2.0、8×8），背景歸零（模擬局部自動對比）
  color_lut      上色 → 用配色表反查回原本的溫度索引（理想的反轉；真實測試集的配色表需另外估計）
INFERNO 只是近似測試集的配色（暗紫→紅→橘→黃→白），不是同一個。
"""
import argparse
import os
import shutil

import cv2
import numpy as np

FG = 14  # 去識別化後背景是純黑；亮度 > 14 視為前景
VARIANTS = ("gray", "color", "color_stretch", "color_clahe", "color_lut")


def colorize(g):
    return cv2.applyColorMap(g, cv2.COLORMAP_INFERNO)


def jpeg(im, q=95):
    return cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)


def stretch(g):
    fg = g > FG
    if fg.sum() < 100:
        return g
    lo, hi = np.percentile(g[fg], [1, 99])
    out = np.clip((g.astype(np.float32) - lo) / max(hi - lo, 1.0) * 255, 0, 255).astype(np.uint8)
    out[~fg] = 0
    return out


def clahe(g):
    out = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    out[g <= FG] = 0
    return out


def lut_inverse():
    """32³ 量化顏色 → 最接近的 INFERNO 索引"""
    pal = colorize(np.arange(256, dtype=np.uint8).reshape(-1, 1)).reshape(-1, 3).astype(np.float32)
    q = (np.arange(32) * 8 + 4).astype(np.float32)
    grid = np.stack(np.meshgrid(q, q, q, indexing="ij"), -1).reshape(-1, 3)
    idx = np.empty(len(grid), np.uint8)
    for i in range(0, len(grid), 4096):
        d = ((grid[i:i + 4096, None, :] - pal[None]) ** 2).sum(-1)
        idx[i:i + 4096] = d.argmin(1)
    return idx.reshape(32, 32, 32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-root", default="outputs/val_split/test")
    ap.add_argument("--out", default="outputs/color_exp")
    args = ap.parse_args()
    inv = lut_inverse()
    src_ir = os.path.join(args.val_root, "IR", "image")
    names = sorted(f for f in os.listdir(src_ir) if f.lower().endswith(".jpg"))
    stats = {v: [] for v in VARIANTS}
    for v in VARIANTS:
        root = os.path.join(args.out, v, "test")
        shutil.rmtree(os.path.join(args.out, v), ignore_errors=True)
        os.makedirs(os.path.join(root, "IR", "image"))
        eo = os.path.join(root, "EO", "image")
        os.makedirs(eo)
        for f in os.listdir(os.path.join(args.val_root, "EO", "image")):
            os.link(os.path.join(args.val_root, "EO", "image", f), os.path.join(eo, f))
    for f in names:
        g = cv2.imread(os.path.join(src_ir, f), cv2.IMREAD_GRAYSCALE)
        col = jpeg(colorize(g))
        col[g <= FG] = 0  # 背景維持純黑，與測試集一致
        bt = cv2.cvtColor(col, cv2.COLOR_BGR2GRAY)
        q = (col // 8).astype(np.intp)
        lut = inv[q[..., 0], q[..., 1], q[..., 2]]
        lut[g <= FG] = 0
        out = {"gray": cv2.merge([g] * 3), "color": col, "color_stretch": cv2.merge([stretch(bt)] * 3),
               "color_clahe": cv2.merge([clahe(bt)] * 3), "color_lut": cv2.merge([lut] * 3)}
        for v, im in out.items():
            cv2.imwrite(os.path.join(args.out, v, "test", "IR", "image", f), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            gg = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            fg = gg[g > FG].astype(np.float32)
            if len(fg) > 100:
                stats[v].append((np.median(fg), fg.std(), np.percentile(fg, 99)))
    print("各版本前景亮度（轉成灰階後；color 版本為 BT.601）：中位數 / 標準差 / P99")
    for v in VARIANTS:
        a = np.median(np.array(stats[v]), 0)
        print("  {:<14} {:.0f} / {:.1f} / {:.0f}".format(v, *a))
    print("已寫入", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
