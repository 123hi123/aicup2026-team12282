# -*- coding: utf-8 -*-
"""偽彩色 IR：整片偏熱（黃白色）的模組標成 hotspot（診斷用：驗證答案是否把整片偏熱算熱斑）。灰階 IR 與 EO 不動。

    python tools/color_warm.py --sub v6.json --out v18.json [--gap 40]

每張彩色圖：每片模組取配色反查溫度階（0–255）的中位數 → Otsu 分成冷、熱兩群；
兩群平均差 >= --gap 才算有明顯偏熱的模組，熱群全部改成 hotspot，冷群全部改成 solar_panel。
差距不足的圖：全部 solar_panel（沒有整片偏熱的模組）。
reason：該圖 v6 熱斑最常見的句子，沒有則用 REASON。
"""
import argparse
import collections
import copy
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from color_blob import pts_of  # noqa: E402
from ir_preprocess_view import estimate_palette, is_color, palette_gray, read  # noqa: E402

REASON = "推測部分電池串運作異常，或其旁路二極體已進入導通狀態。"


def otsu(v):
    v = np.sort(np.asarray(v, float))
    best, thr = -1, None
    for i in range(1, len(v)):
        a, b = v[:i], v[i:]
        s = len(a) * len(b) * (a.mean() - b.mean()) ** 2
        if s > best:
            best, thr = s, (v[i - 1] + v[i]) / 2
    return thr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gap", type=float, default=40)
    args = ap.parse_args()
    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    paths = [p for p in sorted(glob.glob("data/test/IR/image/*.jpg")) if is_color(read(p))]
    pal = estimate_palette(paths)
    out = copy.deepcopy(sub)
    n = collections.Counter()
    fracs = []
    for p in paths:
        key = f"test/IR/image/{os.path.basename(p)}"
        objs = sub.get(key, [])
        if len(objs) < 4:
            continue
        idx = palette_gray(read(p), pal)
        med = []
        for o in objs:
            m = np.zeros(idx.shape, np.uint8)
            cv2.fillPoly(m, [np.round(pts_of(o["points"])).astype(np.int32)], 1)
            m = cv2.erode(m, np.ones((5, 5), np.uint8)) > 0
            med.append(np.median(idx[m]) if m.sum() >= 30 else np.nan)
        med = np.array(med)
        ok = ~np.isnan(med)
        thr = otsu(med[ok])
        hot = ok & (med > thr)
        gap = med[hot].mean() - med[ok & ~hot].mean() if hot.any() and (ok & ~hot).any() else 0
        if gap < args.gap:
            hot[:] = False
            n["圖：沒有明顯偏熱"] += 1
        else:
            n["圖：有偏熱群"] += 1
            fracs.append(hot.sum() / ok.sum())
        rs = collections.Counter(o.get("reason") for o in objs if o["label"] == "hotspot" and o.get("reason"))
        reason = rs.most_common(1)[0][0] if rs else REASON
        for i, o in enumerate(objs):
            if hot[i]:
                out[key][i] = {"label": "hotspot", "points": o["points"],
                               "reason": o["reason"] if o["label"] == "hotspot" else reason}
                n["熱斑"] += 1
            else:
                out[key][i] = {"label": "solar_panel", "points": o["points"]}
                n["正常"] += 1
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, allow_nan=False)
    print(dict(n), f"有偏熱群的圖中，熱群佔模組比例 中位數 {np.median(fracs):.2f}（P10 {np.percentile(fracs, 10):.2f}，P90 {np.percentile(fracs, 90):.2f}）", "→", args.out)


if __name__ == "__main__":
    main()
