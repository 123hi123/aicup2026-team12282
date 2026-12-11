# -*- coding: utf-8 -*-
"""模組內電池片網格分析：拉正模組 → 6 欄 × 10 列小格 → 扣掉整片平面漸層 → 單點熱格（spot）與旁路二極體三等分條狀（stripe）。

    python tools/cell_grid.py extract     # 模擬上色訓練集 + 測試彩色圖 → outputs/cell_grid/{sim,test}.csv（含 v20 原特徵）
    python tools/cell_grid.py eval        # 模擬上色：各分數 AUC / AP / 前段命中率

通道：idx＝配色反查溫度階（0–255）；w＝min(B,G,R) 白色程度。
spot_amp：各格 P95 減去平面（平面用各格平均擬合，排除最熱 10% 格後重擬），取 最大殘差 − 殘差中位數。
stripe：短軸三等分（旁路二極體子串）平均 S1..S3；max_k [S_k − max(其他) − |其他兩段差|]（線性漸層≈0，單段偏熱＞0）。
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
from color_blob import colourise, pts_of  # noqa: E402
from color_learn import feats as v20_feats, knn_z  # noqa: E402
from ir_preprocess_view import estimate_palette, is_color, palette_gray, read  # noqa: E402

OUT = "outputs/cell_grid"
W, H = 36, 60
SUB = r"D:\project\submissions\v6_demote_both.json"


def order_quad(points):
    p = np.asarray(pts_of(points), np.float32)
    if len(p) != 4:
        p = cv2.boxPoints(cv2.minAreaRect(p)).astype(np.float32)
    c = p.mean(0)
    p = p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))]
    e = [np.linalg.norm(p[(i + 1) % 4] - p[i]) for i in range(4)]
    if e[0] + e[2] > e[1] + e[3]:  # 讓第一條邊是短邊
        p = np.roll(p, -1, axis=0)
    return p


def plane_resid(Mb, Pb):
    ii, jj = np.mgrid[0:Mb.shape[0], 0:Mb.shape[1]]
    ok = ~np.isnan(Mb)
    if ok.sum() < 12:
        return None
    X = np.c_[np.ones(ok.sum()), ii[ok], jj[ok]]
    y = Mb[ok]
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ coef
    keep = r <= np.percentile(r, 90)
    if keep.sum() >= 10:
        coef = np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]
    plane = coef[0] + coef[1] * ii + coef[2] * jj
    return Pb - plane


def cell_feats(chs, valid, quad):
    src = order_quad(quad)
    dst = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    M = cv2.getPerspectiveTransform(src, dst)
    vm = cv2.warpPerspective(valid.astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST)[3:H - 3, 2:W - 2] > 0
    out = {}
    for name, ch in chs.items():
        a = cv2.warpPerspective(ch.astype(np.float32), M, (W, H), flags=cv2.INTER_LINEAR)[3:H - 3, 2:W - 2]
        rows = np.array_split(np.arange(a.shape[0]), 10)
        cols = np.array_split(np.arange(a.shape[1]), 6)
        Mb = np.full((10, 6), np.nan)
        Pb = np.full((10, 6), np.nan)
        for i, r in enumerate(rows):
            for j, c in enumerate(cols):
                v = a[np.ix_(r, c)][vm[np.ix_(r, c)]]
                if v.size >= 0.5 * len(r) * len(c):
                    Mb[i, j], Pb[i, j] = v.mean(), np.percentile(v, 95)
        R = plane_resid(Mb, Pb)
        if R is None:
            return None
        Rv = R[~np.isnan(R)]
        med = np.median(Rv)
        amp = float(Rv.max() - med)
        out[f"spot_{name}"] = amp
        out[f"spotz_{name}"] = amp / max(1.4826 * np.median(np.abs(Rv - med)), 2.0)
        S = [np.nanmean(Mb[:, k:k + 2]) for k in (0, 2, 4)]
        st = []
        for k in range(3):
            o = [S[m] for m in range(3) if m != k]
            st.append(S[k] - max(o) - abs(o[0] - o[1]))
        out[f"stripe_{name}"] = float(max(st))
    return out


def module_rows(col, idx, polys_pts):
    """回傳每片模組的 v20 特徵 + 網格特徵（含 kNN z）；無法計算的為 None。"""
    old = v20_feats(col, idx, [pts_of(p) for p in polys_pts])
    valid = col.max(2) > 14
    chs = {"i": idx, "w": col.min(2)}
    new = [cell_feats(chs, valid, p) if o is not None else None for p, o in zip(polys_pts, old)]
    cents = np.array([pts_of(p).mean(0) for p in polys_pts])
    for k in ("spot_i", "spot_w", "stripe_i", "stripe_w"):
        z = knn_z([n[k] if n else np.nan for n in new], cents)
        for n, v in zip(new, z):
            if n:
                n[k + "_k"] = float(v)
    rows = []
    for o, n in zip(old, new):
        rows.append(None if (o is None or n is None) else {**o, **n})
    return rows


def write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


QS = np.linspace(0, 100, 101)


def real_quantiles(cpaths, pal):
    """每張真實偽彩色圖：前景溫度階的 0..100 百分位（101 個值）。"""
    out = []
    for p in cpaths:
        c = read(p)
        idx = palette_gray(c, pal)
        v = idx[c.max(2) > 14].astype(np.float32)
        if v.size > 1000:
            out.append(np.percentile(v, QS))
    return np.array(out)


def colourise_matched(g, pal_u8, rq, rng):
    """灰階 → 依「隨機一張真實偽彩色圖」的溫度階分布做直方圖對齊（保持順序）→ 配色 → JPEG 95。"""
    fg = g > 8
    q_real = rq[rng.integers(len(rq))]
    v = g[fg].astype(np.float32)
    q_g = np.percentile(v, QS) + np.arange(len(QS)) * 1e-4
    q_g = np.maximum.accumulate(q_g)
    idx = np.zeros(g.shape, np.uint8)
    idx[fg] = np.clip(np.round(np.interp(v, q_g, q_real)), 0, 255).astype(np.uint8)
    col = pal_u8[idx]
    col[~fg] = 0
    return cv2.imdecode(cv2.imencode(".jpg", col, [cv2.IMWRITE_JPEG_QUALITY, 95])[1], cv2.IMREAD_COLOR)


def extract_matched():
    """只重做模擬訓練集（直方圖對齊版）→ outputs/cell_grid/sim_match.csv"""
    cpaths = [p for p in sorted(glob.glob("data/test/IR/image/*.jpg")) if is_color(read(p))]
    pal = estimate_palette(cpaths)
    pal_u8 = np.clip(np.round(pal), 0, 255).astype(np.uint8)
    rq = real_quantiles(cpaths, pal)
    rng = np.random.default_rng(0)
    with open("data/train_groups.csv", encoding="utf-8-sig") as f:
        g_of = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    sim = []
    for lp in sorted(glob.glob("data/train/IR/label/*.json")):
        s = os.path.basename(lp)[:-5]
        if g_of.get(s) not in ("G01", "G02", "G03", "G04"):
            continue
        with open(lp, encoding="utf-8") as f:
            sh = [x for x in json.load(f)["shapes"] if x["label"] in ("solar_panel", "hotspot") and len(x["points"]) >= 3]
        if len(sh) < 4:
            continue
        col = colourise_matched(cv2.imread(f"data/train/IR/image/{s}.jpg", cv2.IMREAD_GRAYSCALE), pal_u8, rq, rng)
        for x, r in zip(sh, module_rows(col, palette_gray(col, pal), [x["points"] for x in sh])):
            if r:
                sim.append(dict(r, stem=s, group=g_of[s], y=int(x["label"] == "hotspot")))
    write(f"{OUT}/sim_match.csv", sim)
    print("模擬（直方圖對齊）模組", len(sim), "熱斑", sum(r["y"] for r in sim))


def extract():
    os.makedirs(OUT, exist_ok=True)
    cpaths = [p for p in sorted(glob.glob("data/test/IR/image/*.jpg")) if is_color(read(p))]
    pal = estimate_palette(cpaths)
    pal_u8 = np.clip(np.round(pal), 0, 255).astype(np.uint8)
    with open("data/train_groups.csv", encoding="utf-8-sig") as f:
        g_of = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    sim = []
    for lp in sorted(glob.glob("data/train/IR/label/*.json")):
        s = os.path.basename(lp)[:-5]
        if g_of.get(s) not in ("G01", "G02", "G03", "G04"):
            continue
        with open(lp, encoding="utf-8") as f:
            sh = [x for x in json.load(f)["shapes"] if x["label"] in ("solar_panel", "hotspot") and len(x["points"]) >= 3]
        if len(sh) < 4:
            continue
        col = colourise(cv2.imread(f"data/train/IR/image/{s}.jpg", cv2.IMREAD_GRAYSCALE), pal_u8)
        for x, r in zip(sh, module_rows(col, palette_gray(col, pal), [x["points"] for x in sh])):
            if r:
                sim.append(dict(r, stem=s, group=g_of[s], y=int(x["label"] == "hotspot")))
    write(f"{OUT}/sim.csv", sim)
    print("模擬模組", len(sim), "熱斑", sum(r["y"] for r in sim))
    with open(SUB, encoding="utf-8") as f:
        sub = json.load(f)
    test = []
    for p in cpaths:
        s = os.path.basename(p)[:-4]
        objs = sub.get(f"test/IR/image/{s}.jpg", [])
        if len(objs) < 4:
            continue
        col = read(p)
        for i, r in enumerate(module_rows(col, palette_gray(col, pal), [o["points"] for o in objs])):
            if r:
                test.append(dict(r, stem=s, i=i, label=objs[i]["label"]))
    write(f"{OUT}/test.csv", test)
    print("測試彩色模組", len(test))


def load(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    return rows


def pct(x):
    x = np.where(np.isnan(x), -np.inf, x)
    return x.argsort().argsort() / len(x)


def scores(rows):
    def num(k):
        return np.array([float(r[k]) if r.get(k) not in (None, "", "nan") else np.nan for r in rows])
    S = {}
    S["v20 union"] = np.maximum(pct(num("peak")), pct((pct(num("wpeak")) + pct(num("wpeak_k"))) / 2))
    S["spot_w"] = pct(num("spot_w"))
    S["spotz_w"] = pct(num("spotz_w"))
    S["mean(spot_w,spot_w_k)"] = pct((pct(num("spot_w")) + pct(num("spot_w_k"))) / 2)
    S["mean(spot_i,spot_i_k)"] = pct((pct(num("spot_i")) + pct(num("spot_i_k"))) / 2)
    S["max(spot_w綜合,spot_i綜合)"] = np.maximum(S["mean(spot_w,spot_w_k)"], S["mean(spot_i,spot_i_k)"])
    S["stripe 綜合"] = pct((pct(num("stripe_i")) + pct(num("stripe_i_k"))) / 2)
    S["新 union = max(spot_w綜合, spot_i綜合, stripe綜合)"] = np.maximum(S["max(spot_w綜合,spot_i綜合)"], S["stripe 綜合"])
    S["新 union + peak"] = np.maximum(S["新 union = max(spot_w綜合, spot_i綜合, stripe綜合)"], pct(num("peak")))
    S["mean(wpeak,wpeak_k) 舊"] = pct((pct(num("wpeak")) + pct(num("wpeak_k"))) / 2)
    return S


def evaluate(name="sim"):
    from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC
    rows = load(f"{OUT}/{name}.csv")
    y = np.array([int(r["y"]) for r in rows])
    g = np.array([r["group"] for r in rows])
    n = len(y)
    print(f"模擬上色 G01–G04：模組 {n}，熱斑 {y.sum()}（{y.mean():.2%}）")
    print(f"{'分數':44s} " + "  ".join(f"{gg} AUC/AP" for gg in ("G01", "G02", "G03", "G04")) + "   前2%  前3%  前5% 命中率")
    for name, x in scores(rows).items():
        parts = [f"{AUC(y[g == gg], x[g == gg]):.3f}/{AP(y[g == gg], x[g == gg]):.3f}" for gg in ("G01", "G02", "G03", "G04")]
        o = np.argsort(-x)
        tops = [y[o[:int(n * f)]].mean() for f in (0.02, 0.03, 0.05)]
        print(f"{name:44s} " + "  ".join(parts) + "   " + "  ".join(f"{t:.2f}" for t in tops))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("extract", "eval", "extract_match", "eval_match"))
    a = ap.parse_args()
    {"extract": extract, "eval": evaluate, "extract_match": extract_matched,
     "eval_match": lambda: evaluate("sim_match")}[a.mode]()
