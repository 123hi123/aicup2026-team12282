# -*- coding: utf-8 -*-
"""對照實驗 2：用「從測試集彩色 IR 自動估出的配色表」加上「熱像儀自動色階」把驗證集上色，比較各種轉回灰階的方法。

    python tools/color_ir_experiment2.py --val-root outputs/val_split/test --test-ir data/test/IR/image --out outputs/color_exp2

上色模擬：前景亮度依每張影像的 P1～P99 拉伸到 0～255（模擬熱像儀依該張溫度範圍自動調色階），
再查估出的配色表上色，存 JPEG（品質 95），背景維持純黑。實驗 1 發現真實彩色測試影像轉灰階後的分布，
與「上色 + 自動拉伸」幾乎相同，所以這裡把自動色階放在上色之前。
轉回灰階的版本：
  bt601          官方亮度公式
  bt601_match    官方亮度公式 → 前景亮度分布對齊訓練集（分位數對應）
  palette        配色表反查（v2）
  palette_match  配色表反查 → 對齊訓練集（v3）
  palette_half   配色表反查 → 一半對齊（反查值與對齊值各取一半）
另有 gray（原始灰階）當上限對照。
"""
import argparse
import glob
import os
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ir_preprocess_view import estimate_palette, is_color, palette_gray, read  # noqa: E402

FG = 14
VARIANTS = ("gray", "bt601", "bt601_match", "palette", "palette_match", "palette_half")


def train_quantiles(train_ir, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for p in sorted(glob.glob(os.path.join(train_ir, "*.jpg"))):
        g = read(p)[:, :, 0]
        v = g[g > FG]
        if len(v):
            vals.append(rng.choice(v, min(3000, len(v)), replace=False))
    return np.quantile(np.concatenate(vals).astype(np.float32), np.linspace(0, 1, 1001))


def match(g, fg, target):
    """前景依排名（同值取平均名次）對應到訓練集分位數"""
    v = g[fg].astype(np.float32)
    out = np.zeros(g.shape, np.float32)
    if len(v) < 2:
        return g.astype(np.float32)
    uniq, inv = np.unique(v, return_inverse=True)
    order = np.argsort(v, kind="stable")
    r = np.empty(len(v))
    r[order] = np.arange(len(v))
    r = np.bincount(inv, r)[inv] / np.bincount(inv)[inv]
    out[fg] = np.interp(r / (len(v) - 1), np.linspace(0, 1, 1001), target)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-root", default="outputs/val_split/test")
    ap.add_argument("--test-ir", default="data/test/IR/image")
    ap.add_argument("--train-ir", default="data/train/IR/image")
    ap.add_argument("--out", default="outputs/color_exp2")
    args = ap.parse_args()
    color_test = [p for p in sorted(glob.glob(os.path.join(args.test_ir, "*.jpg"))) if is_color(read(p))]
    pal = estimate_palette(color_test)
    pal_u8 = np.clip(np.round(pal), 0, 255).astype(np.uint8)
    target = train_quantiles(args.train_ir)

    for v in VARIANTS:
        shutil.rmtree(os.path.join(args.out, v), ignore_errors=True)
        os.makedirs(os.path.join(args.out, v, "test", "IR", "image"))
        eo = os.path.join(args.out, v, "test", "EO", "image")
        os.makedirs(eo)
        for f in os.listdir(os.path.join(args.val_root, "EO", "image")):
            os.link(os.path.join(args.val_root, "EO", "image", f), os.path.join(eo, f))
    src = os.path.join(args.val_root, "IR", "image")
    for f in sorted(os.listdir(src)):
        g = cv2.imread(os.path.join(src, f), cv2.IMREAD_GRAYSCALE)
        fg = g > FG
        if fg.sum() > 100:
            lo, hi = np.percentile(g[fg], [1, 99])
            idx = np.clip((g.astype(np.float32) - lo) / max(hi - lo, 1.0) * 255, 0, 255).astype(np.uint8)
        else:
            idx = g
        col = pal_u8[idx]
        col[~fg] = 0
        col = cv2.imdecode(cv2.imencode(".jpg", col, [cv2.IMWRITE_JPEG_QUALITY, 95])[1], cv2.IMREAD_COLOR)
        cfg = col.max(2) > FG
        bt = cv2.cvtColor(col, cv2.COLOR_BGR2GRAY)
        pg = palette_gray(col, pal)
        pm = match(pg, cfg, target)
        out = {"gray": g, "bt601": bt, "bt601_match": match(bt, cfg, target), "palette": pg,
               "palette_match": pm, "palette_half": (pg.astype(np.float32) + pm) / 2}
        for v, im in out.items():
            im = np.clip(np.round(im), 0, 255).astype(np.uint8)
            if v != "gray":
                im[~cfg] = 0
            cv2.imwrite(os.path.join(args.out, v, "test", "IR", "image", f), cv2.merge([im] * 3), [cv2.IMWRITE_JPEG_QUALITY, 95])
    print("已產生 {} 種版本 → {}".format(len(VARIANTS), os.path.abspath(args.out)))


if __name__ == "__main__":
    main()
