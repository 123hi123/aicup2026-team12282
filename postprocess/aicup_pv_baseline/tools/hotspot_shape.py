# -*- coding: utf-8 -*-
"""量化訓練集 IR 熱斑模組內的熱區形狀，檢查能不能分辨不同成因。

    python tools/hotspot_shape.py --train-root data/train --groups data/train_groups.csv --out outputs/hotspot_shape

每個 hotspot 模組（多邊形內）：
  - 參考亮度：同張影像 solar_panel 像素的中位數與 IQR（灰階 IR，亮 = 熱）
  - contrast  ：模組 P95 比參考中位數高幾個 IQR（熱斑有多熱）
  - 熱區      ：比同張影像正常面板 P99 還熱的像素
  - delta     ：熱區平均比模組其餘部分高幾個 IQR（模組內溫差）
  - hot_frac  ：熱區占模組的比例
  - peak      ：模組最亮小點比模組中位數高幾個 IQR；peak_end：它離模組短邊末端多遠（0 = 末端，1 = 中央）
  - elong     ：最大熱區的長寬比（由二階矩算，1 = 圓點，越大越細長）
  - span      ：最大熱區沿自身長軸的長度 ÷ 模組在同方向的長度（1 = 貫穿整片模組）
  - angle     ：最大熱區長軸與模組長邊的夾角（0° = 沿長邊，90° = 垂直）
  - n_blobs   ：熱區塊數；short_px：模組短邊像素數（解析度）
輸出 features.csv、各近似成因的統計，以及 sheet_*.png 縮圖（紅色 = 判定為熱的像素）。
"""
import argparse
import collections
import csv
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reason"))
from common import approx_group, load_labelme  # noqa: E402

SHEET_NAME = {"hotspot/旁路二極體或電池串": "bypass", "hotspot/電池片裂紋": "cellcrack",
              "hotspot/模組板破裂": "modulecrack", "hotspot/隱裂或電性異常": "microcrack",
              "hotspot/其他": "other"}
FEATURES = ("contrast", "delta", "hot_frac", "elong", "span", "angle", "n_blobs", "peak", "peak_end", "short_px")


def poly_mask(points, shape):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(points, np.float32)).astype(np.int32)], 1)
    return m.astype(bool)


def axis_extent(ys, xs, direction):
    proj = xs * direction[0] + ys * direction[1]
    return float(proj.max() - proj.min()) + 1.0


def features(img, mod_mask, ref_med, ref_iqr, ref_hot, points):
    v = img[mod_mask].astype(np.float32)
    # 熱區 = 比同張影像正常面板的 P99 還熱的像素（Otsu 每片模組都會硬切一半，會誇大熱區）
    hot = mod_mask & (img.astype(np.float32) > ref_hot)
    (cx, cy), (rw, rh), ra = cv2.minAreaRect(np.asarray(points, np.float32))
    long_dir = math.radians(ra if rw >= rh else ra + 90)
    hv, cv_ = img[hot].astype(np.float32), img[mod_mask & ~hot].astype(np.float32)
    f = {"contrast": (np.percentile(v, 95) - ref_med) / ref_iqr, "hot_frac": hot.sum() / mod_mask.sum(),
         "delta": (hv.mean() - cv_.mean()) / ref_iqr if len(hv) and len(cv_) else 0.0,
         "short_px": min(rw, rh), "n_blobs": 0, "elong": float("nan"), "span": float("nan"), "angle": float("nan")}
    # 最亮小點（可能是接線盒或匯流處）：模組最亮 0.5% 像素中最大的一塊
    peak = mod_mask & (img >= np.percentile(v, 99.5))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(peak.astype(np.uint8), connectivity=8)
    if n > 1:
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        f["peak"] = (img[lab == k].max() - np.median(v)) / ref_iqr
        d = (math.cos(long_dir), math.sin(long_dir))
        t = ((cent[k][0] - cx) * d[0] + (cent[k][1] - cy) * d[1]) / (max(rw, rh) / 2)
        f["peak_end"] = 1 - min(1.0, abs(t))  # 0 = 在模組短邊末端，1 = 在模組中央
        f["peak_xy"] = (int(cent[k][0]), int(cent[k][1]))
    else:
        f["peak"], f["peak_end"], f["peak_xy"] = 0.0, float("nan"), None
    n, lab, stats, _ = cv2.connectedComponentsWithStats(hot.astype(np.uint8), connectivity=8)
    big = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 4]
    f["n_blobs"] = len(big)
    if not big:
        return f, hot
    k = max(big, key=lambda i: stats[i, cv2.CC_STAT_AREA])
    ys, xs = np.nonzero(lab == k)
    cov = np.cov(np.vstack([xs, ys])) if len(xs) > 2 else np.eye(2)
    w, vec = np.linalg.eigh(cov)
    f["elong"] = math.sqrt(max(w[1], 1e-6) / max(w[0], 1e-6))
    d = vec[:, 1]
    my, mx = np.nonzero(mod_mask)
    f["span"] = axis_extent(ys, xs, d) / axis_extent(my, mx, d)
    a = abs(math.degrees(math.atan2(d[1], d[0]) - long_dir)) % 180
    f["angle"] = min(a, 180 - a)
    return f, hot


def thumb(img, hot, points, peak_xy, size=112):
    x, y, w, h = cv2.boundingRect(np.round(np.asarray(points, np.float32)).astype(np.int32))
    p = max(2, int(0.15 * max(w, h)))
    y0, y1, x0, x1 = max(0, y - p), min(img.shape[0], y + h + p), max(0, x - p), min(img.shape[1], x + w + p)
    crop = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
    crop[hot[y0:y1, x0:x1]] = (0.4 * crop[hot[y0:y1, x0:x1]] + (0, 0, 153)).astype(np.uint8)
    s = size / max(crop.shape[:2])
    crop = cv2.resize(crop, (max(1, round(crop.shape[1] * s)), max(1, round(crop.shape[0] * s))),
                      interpolation=cv2.INTER_NEAREST)
    if peak_xy:  # 黃圈 = 最亮小點
        cv2.circle(crop, (round((peak_xy[0] - x0) * s), round((peak_xy[1] - y0) * s)), 6, (0, 255, 255), 1)
    tile = np.zeros((size + 14, size, 3), np.uint8)
    tile[:crop.shape[0], :crop.shape[1]] = crop
    return tile


def auc(pos, neg):
    """Mann-Whitney AUC：隨機取一個正例，它的值大於隨機反例的機率（0.5 = 分不開）"""
    pos, neg = [x for x in pos if not math.isnan(x)], [x for x in neg if not math.isnan(x)]
    if not pos or not neg:
        return float("nan")
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def summarize(rows, title):
    print("\n=== {} ===".format(title))
    by = collections.defaultdict(list)
    for r in rows:
        by[r["cause"]].append(r)
    print("{:<26}{:>4}  ".format("近似成因", "n") + "  ".join("{:>14}".format(k) for k in FEATURES))
    for c in sorted(by):
        cells = []
        for k in FEATURES:
            v = np.array([r[k] for r in by[c] if not math.isnan(r[k])])
            cells.append("{:>5.2f} [{:.2f}-{:.2f}]".format(*np.percentile(v, [50, 25, 75])) if len(v) else "-")
        print("{:<26}{:>4}  ".format(c, len(by[c])) + "  ".join("{:>14}".format(x) for x in cells))
    print("AUC（某成因 vs 其他成因；>0.7 或 <0.3 才算有分辨力）")
    for c in sorted(by):
        if len(by[c]) < 3:
            continue
        rest = [r for r in rows if r["cause"] != c]
        print("  {:<26}".format(c) + "  ".join("{}={:.2f}".format(k, auc([r[k] for r in by[c]], [r[k] for r in rest]))
                                              for k in FEATURES))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", default="data/train")
    ap.add_argument("--groups", default="data/train_groups.csv")
    ap.add_argument("--out", default="outputs/hotspot_shape")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    with open(args.groups, encoding="utf-8-sig") as f:
        g_of = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}

    rows, thumbs = [], collections.defaultdict(list)
    ldir = os.path.join(args.train_root, "IR", "label")
    for fn in sorted(os.listdir(ldir)):
        stem = fn[:-5]
        W, H, objs = load_labelme(os.path.join(ldir, fn))
        hs = [o for o in objs if o["label"] == "hotspot" and o["reason"]]
        if not hs:
            continue
        img = cv2.imread(os.path.join(args.train_root, "IR", "image", stem + ".jpg"), cv2.IMREAD_GRAYSCALE)
        panels = [o for o in objs if o["label"] == "solar_panel"] or objs
        ref = np.zeros(img.shape, bool)
        for o in panels:
            ref |= poly_mask(o["points"], img.shape)
        q1, med, q3, p99 = np.percentile(img[ref], [25, 50, 75, 99])
        iqr = max(q3 - q1, 1.0)
        _, _, eo_objs = load_labelme(os.path.join(args.train_root, "EO", "label", fn))
        eo_crack = sum(o["label"] == "crack" for o in eo_objs)
        for o in hs:
            m = poly_mask(o["points"], img.shape)
            if m.sum() < 4:
                continue
            f, hot = features(img, m, med, iqr, p99, o["points"])
            peak_xy = f.pop("peak_xy")
            cause = approx_group("hotspot", o["reason"])
            rows.append(dict(f, stem=stem, group=g_of.get(stem, "?"), cause=cause, eo_crack=eo_crack,
                             n_panels=len([x for x in objs if x["label"] == "solar_panel"]), reason=o["reason"]))
            if len(thumbs[cause]) < 40:
                thumbs[cause].append(thumb(img, hot, o["points"], peak_xy))

    with open(os.path.join(args.out, "features.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summarize(rows, "全部訓練集 hotspot（成因和拍攝群組高度綁定，差異可能來自場景而非物理）")
    summarize([r for r in rows if r["group"] == "G04"], "只看 G04（同一場景內比較，排除場景差異）")
    print("\n各成因的拍攝群組分布：")
    for c in sorted({r["cause"] for r in rows}):
        print("  {:<26}{}".format(c, dict(collections.Counter(r["group"] for r in rows if r["cause"] == c))))
    for c, ts in thumbs.items():
        cols = 8
        while len(ts) % cols:
            ts.append(np.zeros_like(ts[0]))
        sheet = np.vstack([np.hstack(ts[i:i + cols]) for i in range(0, len(ts), cols)])
        cv2.imwrite(os.path.join(args.out, "sheet_{}.png".format(SHEET_NAME.get(c, "x"))), sheet)
    print("\n已寫入", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
