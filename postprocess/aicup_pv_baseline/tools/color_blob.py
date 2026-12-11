# -*- coding: utf-8 -*-
"""直接在偽彩色 IR 上找「白色熱點」的模組分數。

    python tools/color_blob.py sim                     # 訓練集灰階 → 依測試配色上色（含每張自動色階、JPEG）→ 量 AUC
    python tools/color_blob.py test --sub v6.json      # 測試集彩色圖：算每片模組分數，存 outputs/color_blob/test_modules.csv

每片模組（多邊形內縮 2 px）特徵：
  peak     模組內 P99.5 − 模組中位數（配色反查的溫度階，0–255）           → 和自己比
  blob     模組內 ≥ 中位數 + 30 階 的像素比例                            → 熱區大小
  spot_k   模組 P99.5 與最近 8 片模組比的 robust z                         → 和鄰居比
  white_k  模組 min(B,G,R) 的 P99.5 與最近 8 片比的 robust z（白色＝色階最熱端）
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
from ir_preprocess_view import estimate_palette, is_color, palette_gray, read  # noqa: E402

FG = 8
GROUPS = ("G01", "G02", "G03", "G04")


def pts_of(points):
    p = np.asarray(points, np.float64)
    if len(p) == 2:
        (x0, y0), (x1, y1) = p
        p = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    return p


def knn_z(vals, cents, k=8):
    vals = np.asarray(vals, float)
    out = np.full(len(vals), np.nan)
    for i in range(len(vals)):
        d = np.linalg.norm(cents - cents[i], axis=1)
        d[i] = np.inf
        nb = np.argsort(d)[:k]
        nv = vals[nb][~np.isnan(vals[nb])]
        if len(nv) < 3 or np.isnan(vals[i]):
            continue
        med = np.median(nv)
        out[i] = (vals[i] - med) / max(np.median(np.abs(nv - med)) * 1.4826, 1.0)
    return out


def module_feats(col, idx, polys):
    wmin = col.min(2)
    rows, spots, whites, cents = [], [], [], []
    k = np.ones((5, 5), np.uint8)
    for p in polys:
        m = np.zeros(idx.shape, np.uint8)
        cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
        m = cv2.erode(m, k) > 0
        cents.append(p.mean(0))
        if m.sum() < 30:
            rows.append(None); spots.append(np.nan); whites.append(np.nan)
            continue
        v = idx[m].astype(np.float32)
        med, p995 = np.median(v), np.percentile(v, 99.5)
        rows.append(dict(peak=float(p995 - med), blob=float((v >= med + 30).mean())))
        spots.append(p995)
        whites.append(np.percentile(wmin[m], 99.5))
    sk, wk = knn_z(spots, np.array(cents)), knn_z(whites, np.array(cents))
    for r, a, b in zip(rows, sk, wk):
        if r is not None:
            r["spot_k"], r["white_k"] = float(a), float(b)
    return rows


def colourise(g, pal_u8):
    fg = g > FG
    lo, hi = np.percentile(g[fg], [1, 99]) if fg.sum() > 100 else (0, 255)
    i = np.clip((g.astype(np.float32) - lo) / max(hi - lo, 1.0) * 255, 0, 255).astype(np.uint8)
    col = pal_u8[i]
    col[~fg] = 0
    return cv2.imdecode(cv2.imencode(".jpg", col, [cv2.IMWRITE_JPEG_QUALITY, 95])[1], cv2.IMREAD_COLOR)


def auc_table(rows, keys):
    from sklearn.metrics import roc_auc_score
    y = np.array([r["y"] for r in rows]); g = np.array([r["group"] for r in rows])
    for kname in keys:
        x = np.array([r[kname] for r in rows], float); x = np.where(np.isnan(x), np.nanmedian(x), x)
        parts = [f"{gg} {roc_auc_score(y[g == gg], x[g == gg]):.3f}" for gg in GROUPS if 0 < y[g == gg].sum() < (g == gg).sum()]
        print(f"  {kname:8s} 全部 {roc_auc_score(y, x):.3f}  " + "  ".join(parts))


def sim(args, pal):
    pal_u8 = np.clip(np.round(pal), 0, 255).astype(np.uint8)
    with open("data/train_groups.csv", encoding="utf-8-sig") as f:
        g_of = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    rows_c, rows_g = [], []
    for lp in sorted(glob.glob("data/train/IR/label/*.json")):
        s = os.path.basename(lp)[:-5]
        if g_of.get(s) not in GROUPS:
            continue
        with open(lp, encoding="utf-8") as f:
            sh = [x for x in json.load(f)["shapes"] if x["label"] in ("solar_panel", "hotspot") and len(x["points"]) >= 3]
        if len(sh) < 4:
            continue
        g = cv2.imread(f"data/train/IR/image/{s}.jpg", cv2.IMREAD_GRAYSCALE)
        polys = [pts_of(x["points"]) for x in sh]
        col = colourise(g, pal_u8)
        for rows, c, idx in ((rows_c, col, palette_gray(col, pal)), (rows_g, cv2.merge([g, g, g]), g)):
            for x, r in zip(sh, module_feats(c, idx, polys)):
                if r:
                    rows.append(dict(r, y=int(x["label"] == "hotspot"), group=g_of[s]))
    print(f"訓練集 G01–G04 模組 {len(rows_c)}（熱斑 {sum(r['y'] for r in rows_c)}）")
    print("原始灰階：")
    auc_table(rows_g, ("peak", "blob", "spot_k"))
    print("模擬偽彩色（測試配色 + 每張自動色階 + JPEG）→ 配色反查：")
    auc_table(rows_c, ("peak", "blob", "spot_k", "white_k"))


def test(args, pal, color_paths):
    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    os.makedirs("outputs/color_blob", exist_ok=True)
    out = []
    for p in color_paths:
        s = os.path.basename(p)[:-4]
        key = f"test/IR/image/{s}.jpg"
        objs = sub.get(key, [])
        if len(objs) < 4:
            continue
        col = read(p)
        idx = palette_gray(col, pal)
        for i, (o, r) in enumerate(zip(objs, module_feats(col, idx, [pts_of(o["points"]) for o in objs]))):
            if r:
                out.append(dict(r, stem=s, i=i, label=o["label"]))
    with open("outputs/color_blob/test_modules.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    lab = np.array([r["label"] for r in out])
    print(f"彩色測試模組 {len(out)}；v6 判熱斑 {(lab == 'hotspot').sum()}")
    for kname in ("peak", "blob", "spot_k", "white_k"):
        x = np.array([r[kname] for r in out], float)
        print(f"  {kname:8s} 中位數：v6熱斑 {np.nanmedian(x[lab == 'hotspot']):.2f}  其他 {np.nanmedian(x[lab != 'hotspot']):.2f}   "
              f"P95(全部) {np.nanpercentile(x, 95):.2f}  P99 {np.nanpercentile(x, 99):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("sim", "test"))
    ap.add_argument("--sub", default=r"D:\project\submissions\v6_demote_both.json")
    args = ap.parse_args()
    color_paths = [p for p in sorted(glob.glob("data/test/IR/image/*.jpg")) if is_color(read(p))]
    pal = estimate_palette(color_paths)
    (sim if args.mode == "sim" else lambda a, p: test(a, p, color_paths))(args, pal)


if __name__ == "__main__":
    main()
