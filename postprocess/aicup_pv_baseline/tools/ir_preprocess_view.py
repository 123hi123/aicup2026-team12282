# -*- coding: utf-8 -*-
"""產生 IR 前處理比較圖，給人眼觀察：彩色測試 IR 在各種轉灰階方式下的樣子，以及訓練集灰階 IR 作對照。

    python tools/ir_preprocess_view.py --test-ir data/test/IR/image --train-ir data/train/IR/image --out outputs/ir_preprocess_view

每列一張影像，由左到右：
  color    原始彩色
  BT601    官方 baseline 的亮度公式轉灰階
  rank     BT601 後，前景像素改用「在整張圖排第幾名」（百分位數）表示
  palette  依自動估計的配色表反查溫度順序
配色表估計：收集所有彩色影像前景像素，依 BT601 亮度分 64 段，每段取顏色中位數，依亮度連成一條由暗到亮的曲線；
每個像素換成曲線上最接近的位置。全程自動、不使用任何標註。
"""
import argparse
import os
import random

import cv2
import numpy as np

FG = 14
SIZE = (320, 256)


def read(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def is_color(im):
    px = im.astype(np.int16)
    return float((px.max(2) - px.min(2)).mean()) > 2.0


def estimate_palette(paths, bins=64, per_image=4000, seed=0):
    rng = np.random.default_rng(seed)
    cols = []
    for p in paths:
        im = read(p)
        fg = im.max(2) > FG
        px = im[fg]
        if len(px):
            cols.append(px[rng.choice(len(px), min(per_image, len(px)), replace=False)])
    cols = np.concatenate(cols).astype(np.float32)
    luma = cols @ np.array([0.114, 0.587, 0.299], np.float32)  # BGR
    edges = np.quantile(luma, np.linspace(0, 1, bins + 1))
    curve = []
    for i in range(bins):
        m = (luma >= edges[i]) & (luma <= edges[i + 1])
        if m.sum() > 20:
            curve.append(np.median(cols[m], 0))
    curve = np.array(curve)
    t = np.linspace(0, len(curve) - 1, 256)  # 內插成 256 階
    return np.stack([np.interp(t, np.arange(len(curve)), curve[:, c]) for c in range(3)], 1).astype(np.float32)


def palette_gray(im, pal):
    fg = im.max(2) > FG
    px = im[fg].astype(np.float32)
    out = np.zeros(im.shape[:2], np.uint8)
    idx = np.empty(len(px), np.uint8)
    for i in range(0, len(px), 20000):
        d = ((px[i:i + 20000, None, :] - pal[None]) ** 2).sum(-1)
        idx[i:i + 20000] = d.argmin(1)
    out[fg] = idx
    return out


def rank_gray(g):
    fg = g > FG
    out = np.zeros_like(g)
    v = g[fg]
    if len(v):
        order = np.argsort(np.argsort(v, kind="stable"), kind="stable")
        out[fg] = (1 + order * 254 / max(len(v) - 1, 1)).astype(np.uint8)
    return out


def label(im, text):
    im = cv2.resize(im if im.ndim == 3 else cv2.cvtColor(im, cv2.COLOR_GRAY2BGR), SIZE, interpolation=cv2.INTER_AREA)
    cv2.putText(im, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-ir", default="data/test/IR/image")
    ap.add_argument("--train-ir", default="data/train/IR/image")
    ap.add_argument("--out", default="outputs/ir_preprocess_view")
    ap.add_argument("--n", type=int, default=12)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    test = [os.path.join(args.test_ir, f) for f in sorted(os.listdir(args.test_ir)) if f.endswith(".jpg")]
    color = [p for p in test if is_color(read(p))]
    pal = estimate_palette(color)
    sw = np.repeat(pal[None].astype(np.uint8), 40, 0)
    cv2.imwrite(os.path.join(args.out, "palette_estimated.png"), cv2.resize(sw, (768, 40), interpolation=cv2.INTER_NEAREST))

    random.seed(0)
    pick = sorted(random.sample(color, min(args.n, len(color))))
    for i in range(0, len(pick), 4):
        rows = []
        for p in pick[i:i + 4]:
            im = read(p)
            bt = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            name = os.path.splitext(os.path.basename(p))[0]
            rows.append(np.hstack([label(im, name + " color"), label(bt, "BT601"), label(rank_gray(bt), "rank"),
                                   label(palette_gray(im, pal), "palette")]))
        cv2.imwrite(os.path.join(args.out, "test_color_{}.jpg".format(i // 4 + 1)), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])

    train = [os.path.join(args.train_ir, f) for f in sorted(os.listdir(args.train_ir)) if f.endswith(".jpg")]
    rows = []
    for p in sorted(random.sample(train, 8)):
        g = read(p)[:, :, 0]
        name = os.path.splitext(os.path.basename(p))[0]
        rows.append(np.hstack([label(g, name + " train gray"), label(rank_gray(g), "rank")]))
    cv2.imwrite(os.path.join(args.out, "train_gray.jpg"), np.vstack([np.hstack(rows[i:i + 2]) for i in range(0, 8, 2)]),
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("彩色測試 IR {} 張，已估計配色表並輸出到 {}".format(len(color), os.path.abspath(args.out)))


if __name__ == "__main__":
    main()
