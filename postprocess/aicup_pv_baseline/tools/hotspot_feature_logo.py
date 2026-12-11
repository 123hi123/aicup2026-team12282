# -*- coding: utf-8 -*-
"""熱斑物理特徵的「留一群組」測試：特徵在沒看過的場景（群組）上還能不能分出熱斑。

    python tools/hotspot_feature_logo.py --train-root data/train --groups data/train_groups.csv --out outputs/hotspot_logo

資料：訓練集每張 IR 的所有模組（solar_panel + hotspot，使用標註多邊形），每張至少 3 片模組。
特徵（都是同張影像內的相對值，不依賴絕對溫度）：
  spot_z    模組最亮 0.5% 亮度（接線盒附近亮點）在同圖模組間的穩健 z 值
  body_z    模組亮度中位數在同圖模組間的穩健 z 值（整片偏熱）
  hot_frac  比同圖 solar_panel P99 還熱的像素占模組比例
  delta     熱區與模組其餘部分的亮度差（以同圖面板 IQR 為單位）
  elong / span / angle / n_blobs   最大熱區的長寬比、貫穿長度、與模組長邊夾角、熱區塊數
  peak / peak_end                  最亮小點的強度與位置（0 = 短邊末端）
驗證：留一群組（G01～G04 輪流當測試；G05～G12 只有正常模組，永遠在訓練）。
模型：HistGradientBoosting（預設參數，class_weight balanced）；門檻只用訓練群組的 OOF 預測挑 F1 最高者。
"""
import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hotspot_shape import features, poly_mask  # noqa: E402

COLS = ("spot_z", "body_z", "hot_frac", "delta", "elong", "span", "angle", "n_blobs", "peak", "peak_end")
SETS = {"只用亮點 spot_z": ["spot_z"], "只用整片亮度 body_z": ["body_z"], "全部物理特徵": list(COLS)}
TEST_GROUPS = ("G01", "G02", "G03", "G04")


def robust_z(a):
    med = np.nanmedian(a)
    return (a - med) / max(np.nanmedian(np.abs(a - med)) * 1.4826, 1.0)


def extract(train_root, g_of):
    rows = []
    d = os.path.join(train_root, "IR", "label")
    for fn in sorted(os.listdir(d)):
        stem = fn[:-5]
        with open(os.path.join(d, fn), encoding="utf-8") as f:
            mods = [s for s in json.load(f)["shapes"] if s["label"] in ("solar_panel", "hotspot") and len(s["points"]) >= 3]
        if len(mods) < 3:
            continue
        img = cv2.imread(os.path.join(train_root, "IR", "image", stem + ".jpg"), cv2.IMREAD_GRAYSCALE)
        masks = [poly_mask(s["points"], img.shape) for s in mods]
        ok = [m.sum() >= 30 for m in masks]
        ref = np.zeros(img.shape, bool)
        for s, m, k in zip(mods, masks, ok):
            if k and s["label"] == "solar_panel":
                ref |= m
        if ref.sum() < 100:
            ref = np.any([m for m, k in zip(masks, ok) if k], axis=0)
        q1, med, q3, p99 = np.percentile(img[ref], [25, 50, 75, 99])
        iqr = max(q3 - q1, 1.0)
        spot = np.array([np.percentile(img[m], 99.5) if k else np.nan for m, k in zip(masks, ok)])
        body = np.array([np.median(img[m]) if k else np.nan for m, k in zip(masks, ok)])
        zs, zb = robust_z(spot), robust_z(body)
        for s, m, k, a, b in zip(mods, masks, ok, zs, zb):
            if not k:
                continue
            f, _ = features(img, m, med, iqr, p99, s["points"])
            f.pop("peak_xy", None)
            rows.append(dict(f, spot_z=a, body_z=b, group=g_of.get(stem, "?"), stem=stem, y=int(s["label"] == "hotspot")))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", default="data/train")
    ap.add_argument("--groups", default="data/train_groups.csv")
    ap.add_argument("--out", default="outputs/hotspot_logo")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    with open(args.groups, encoding="utf-8-sig") as f:
        g_of = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    cache = os.path.join(args.out, "module_features.csv")
    if os.path.exists(cache):
        with open(cache, encoding="utf-8-sig") as f:
            rows = [dict(r, **{c: float(r[c]) for c in COLS}, y=int(r["y"])) for r in csv.DictReader(f)]
    else:
        rows = extract(args.train_root, g_of)
        with open(cache, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    X = np.array([[r[c] for c in COLS] for r in rows], float)
    y = np.array([r["y"] for r in rows])
    grp = np.array([r["group"] for r in rows])
    print("模組 {}，熱斑 {}；各群組熱斑：{}".format(len(y), y.sum(), {g: int(y[grp == g].sum()) for g in TEST_GROUPS}))

    report = []
    for name, cols in SETS.items():
        idx = [COLS.index(c) for c in cols]
        print("\n=== {} ===".format(name))
        print("{:<6}{:>8}{:>8}{:>8}{:>8}{:>8}".format("測試群組", "熱斑數", "AUC", "F1", "P", "R"))
        for g in TEST_GROUPS:
            tr, te = grp != g, grp == g
            if y[te].sum() == 0:
                continue
            # 門檻：在訓練群組內再做一次留一群組，取 OOF 機率上 F1 最高的門檻
            oof = np.full(tr.sum(), np.nan)
            trg = grp[tr]
            for h in TEST_GROUPS:
                if h == g or y[tr][trg == h].sum() == 0:
                    continue
                inner_tr, inner_te = trg != h, trg == h
                m = HistGradientBoostingClassifier(class_weight="balanced", random_state=0)
                m.fit(X[tr][inner_tr][:, idx], y[tr][inner_tr])
                oof[inner_te] = m.predict_proba(X[tr][inner_te][:, idx])[:, 1]
            k = ~np.isnan(oof)
            ths = np.unique(np.quantile(oof[k], np.linspace(0.5, 0.9999, 400)))
            thr = max(ths, key=lambda t: f1_score(y[tr][k], oof[k] >= t))
            m = HistGradientBoostingClassifier(class_weight="balanced", random_state=0).fit(X[tr][:, idx], y[tr])
            p = m.predict_proba(X[te][:, idx])[:, 1]
            pred = p >= thr
            tp = int((pred & (y[te] == 1)).sum())
            P = tp / max(pred.sum(), 1)
            R = tp / max(y[te].sum(), 1)
            f1 = 2 * P * R / (P + R) if P + R else 0.0
            auc = roc_auc_score(y[te], p)
            print("{:<8}{:>8}{:>8.3f}{:>8.3f}{:>8.3f}{:>8.3f}".format(g, int(y[te].sum()), auc, f1, P, R))
            report.append({"特徵組": name, "測試群組": g, "熱斑數": int(y[te].sum()), "AUC": round(auc, 3),
                           "F1": round(f1, 3), "P": round(P, 3), "R": round(R, 3)})
    with open(os.path.join(args.out, "logo_results.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(report[0]))
        w.writeheader()
        w.writerows(report)
    print("\n已寫入", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
