# -*- coding: utf-8 -*-
"""偽彩色 IR 熱斑分類器：在「模擬上色」的訓練集學，套用到真實彩色測試圖。

    python tools/color_learn.py extract     # 抽特徵 → outputs/color_blob/sim_feats.csv、test_feats.csv（較久）
    python tools/color_learn.py eval        # 留一群組（G01–G04）比較：分類器 vs 只用 peak
    python tools/color_learn.py predict     # 全部訓練 → outputs/color_blob/test_learn.csv（含 prob）

模擬上色：訓練灰階 → 每張 P1–P99 自動色階 → 測試集估計的配色 → JPEG → 配色反查（與測試圖同一流程）。
G05–G12（全部正常）只當訓練負樣本，不參與評估。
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
from ir_preprocess_view import estimate_palette, is_color, palette_gray, read  # noqa: E402

OUT = "outputs/color_blob"
GROUPS = ("G01", "G02", "G03", "G04")
FEATS = ("med", "peak", "big", "nblob", "hotfrac", "elong", "wpeak", "std", "rank_peak",
         "spot_k", "white_k", "med_k", "peak_k", "wpeak_k", "big_k")
SUB = r"D:\project\submissions\v6_demote_both.json"


def knn_z(vals, cents, k=8):
    vals = np.asarray(vals, float)
    out = np.full(len(vals), np.nan)
    for i in range(len(vals)):
        d = np.linalg.norm(cents - cents[i], axis=1)
        d[i] = np.inf
        nv = vals[np.argsort(d)[:k]]
        nv = nv[~np.isnan(nv)]
        if len(nv) < 3 or np.isnan(vals[i]):
            continue
        med = np.median(nv)
        out[i] = (vals[i] - med) / max(np.median(np.abs(nv - med)) * 1.4826, 1.0)
    return out


def feats(col, idx, polys):
    wmin = col.min(2)
    ker = np.ones((5, 5), np.uint8)
    per, cents = [], []
    for p in polys:
        m = np.zeros(idx.shape, np.uint8)
        cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
        m = cv2.erode(m, ker) > 0
        cents.append(p.mean(0))
        if m.sum() < 30:
            per.append(None)
            continue
        v = idx[m].astype(np.float32)
        med, p995 = float(np.median(v)), float(np.percentile(v, 99.5))
        peak = p995 - med
        hot = m & (idx >= med + max(0.5 * peak, 15))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(hot.astype(np.uint8), connectivity=8)
        areas = stats[1:, cv2.CC_STAT_AREA] if n > 1 else np.array([])
        big = float(areas.max() / m.sum()) if len(areas) else 0.0
        elong = 1.0
        if len(areas):
            ys, xs = np.nonzero(lab == 1 + int(areas.argmax()))
            if len(xs) >= 5:
                ev = np.sort(np.linalg.eigvalsh(np.cov(np.vstack([xs, ys]))))
                elong = float(np.sqrt(ev[1] / max(ev[0], 1e-3)))
        wm = wmin[m].astype(np.float32)
        per.append(dict(med=med, peak=peak, big=big, nblob=float(len(areas)), hotfrac=float(hot.sum() / m.sum()),
                        elong=elong, wpeak=float(np.percentile(wm, 99.5) - np.median(wm)), std=float(v.std()),
                        _p995=p995, _wp=float(np.percentile(wm, 99.5))))
    cents = np.array(cents)
    col_of = lambda k: [r[k] if r else np.nan for r in per]  # noqa: E731
    z = {"spot_k": knn_z(col_of("_p995"), cents), "white_k": knn_z(col_of("_wp"), cents),
         "med_k": knn_z(col_of("med"), cents), "peak_k": knn_z(col_of("peak"), cents),
         "wpeak_k": knn_z(col_of("wpeak"), cents), "big_k": knn_z(col_of("big"), cents)}
    pk = np.array(col_of("peak"))
    ok = ~np.isnan(pk)
    rank = np.full(len(pk), np.nan)
    rank[ok] = pk[ok].argsort().argsort() / max(ok.sum() - 1, 1)
    rows = []
    for i, r in enumerate(per):
        if r is None:
            rows.append(None)
            continue
        d = {k: v for k, v in r.items() if not k.startswith("_")}
        d.update({k: float(z[k][i]) for k in z})
        d["rank_peak"] = float(rank[i])
        rows.append(d)
    return rows


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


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
        with open(lp, encoding="utf-8") as f:
            sh = [x for x in json.load(f)["shapes"] if x["label"] in ("solar_panel", "hotspot") and len(x["points"]) >= 3]
        if len(sh) < 4:
            continue
        col = colourise(cv2.imread(f"data/train/IR/image/{s}.jpg", cv2.IMREAD_GRAYSCALE), pal_u8)
        for x, r in zip(sh, feats(col, palette_gray(col, pal), [pts_of(x["points"]) for x in sh])):
            if r:
                sim.append(dict(r, stem=s, group=g_of.get(s, "?"), y=int(x["label"] == "hotspot")))
    write(f"{OUT}/sim_feats.csv", sim)
    print("模擬訓練模組", len(sim))
    with open(SUB, encoding="utf-8") as f:
        sub = json.load(f)
    test = []
    for p in cpaths:
        s = os.path.basename(p)[:-4]
        objs = sub.get(f"test/IR/image/{s}.jpg", [])
        if len(objs) < 4:
            continue
        col = read(p)
        for i, r in enumerate(feats(col, palette_gray(col, pal), [pts_of(o["points"]) for o in objs])):
            if r:
                test.append(dict(r, stem=s, i=i, label=objs[i]["label"]))
    write(f"{OUT}/test_feats.csv", test)
    print("測試彩色模組", len(test))


def load(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    X = np.array([[float(r[k]) if r[k] not in ("", "nan") else np.nan for k in FEATS] for r in rows])
    return rows, X


def model():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced",
                                          random_state=0)


def evaluate():
    from sklearn.metrics import average_precision_score, roc_auc_score
    rows, X = load(f"{OUT}/sim_feats.csv")
    y = np.array([int(r["y"]) for r in rows])
    g = np.array([r["group"] for r in rows])
    ip = FEATS.index("peak")
    print("留一群組（模擬彩色）  AUC / AP（AP＝熱斑排在前面的程度，越接近 1 越好；隨機＝熱斑比例）")
    for gg in GROUPS:
        te = g == gg
        clf = model().fit(X[~te], y[~te])
        p = clf.predict_proba(X[te])[:, 1]
        pk = np.nan_to_num(X[te, ip], nan=-1)
        print(f"  {gg}: 分類器 AUC {roc_auc_score(y[te], p):.3f} AP {average_precision_score(y[te], p):.3f}   "
              f"只用 peak AUC {roc_auc_score(y[te], pk):.3f} AP {average_precision_score(y[te], pk):.3f}   "
              f"（熱斑 {y[te].sum()}/{te.sum()}）")


def predict():
    rows, X = load(f"{OUT}/sim_feats.csv")
    y = np.array([int(r["y"]) for r in rows])
    clf = model().fit(X, y)
    trows, TX = load(f"{OUT}/test_feats.csv")
    p = clf.predict_proba(TX)[:, 1]
    for r, v in zip(trows, p):
        r["prob"] = float(v)
    write(f"{OUT}/test_learn.csv", trows)
    lab = np.array([r["label"] for r in trows])
    print(f"測試彩色模組 {len(p)}；prob 中位數 v6熱斑 {np.median(p[lab == 'hotspot']):.3f} 其他 {np.median(p[lab != 'hotspot']):.3f}")
    for t in (0.5, 0.7, 0.9):
        print(f"  prob ≥ {t}: {(p >= t).sum()} 片")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("extract", "eval", "predict"))
    a = ap.parse_args()
    {"extract": extract, "eval": evaluate, "predict": predict}[a.mode]()
