# -*- coding: utf-8 -*-
"""比較幾種「這片模組是不是熱斑」的判斷方式在沒看過的群組上的表現（留一群組，門檻只用其他群組挑）。

    python tools/hotspot_rules_logo.py

資料：outputs/hotspot_logo/module_features.csv（hotspot_feature_logo.py 產生，訓練集標註模組的特徵）。
方式：
  A  spot_z > t（固定門檻）
  B  spot_z > t 且是同圖 spot_z 前 k 名（影像內排名）
  C  (spot_z > t) 或 條狀（hot_frac 0.15～0.5、elong ≥ 3、span ≥ 0.8、angle ≤ 10）
  D  邏輯迴歸（spot_z、delta、hot_frac；標準化、class_weight balanced），機率門檻
每種方式的參數在「其他群組」（含 G05～G12）上挑 F1 最高者，再套到測試群組。
"""
import collections
import csv

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

TEST_GROUPS = ("G01", "G02", "G03", "G04")


def load():
    with open("outputs/hotspot_logo/module_features.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    def fl(r, k):
        try:
            v = float(r[k])
            return v if np.isfinite(v) else 0.0
        except ValueError:
            return 0.0
    cols = ("spot_z", "delta", "hot_frac", "elong", "span", "angle")
    F = {c: np.array([fl(r, c) for r in rows]) for c in cols}
    y = np.array([int(r["y"]) for r in rows])
    g = np.array([r["group"] for r in rows])
    stem = np.array([r["stem"] for r in rows])
    # 同圖 spot_z 排名（1 = 最亮）
    rank = np.zeros(len(rows), int)
    by = collections.defaultdict(list)
    for i, s in enumerate(stem):
        by[s].append(i)
    for idx in by.values():
        order = sorted(idx, key=lambda i: -F["spot_z"][i])
        for r, i in enumerate(order, 1):
            rank[i] = r
    F["rank"] = rank
    F["stripe"] = ((F["hot_frac"] >= 0.15) & (F["hot_frac"] <= 0.5) & (F["elong"] >= 3) & (F["span"] >= 0.8) & (F["angle"] <= 10)).astype(int)
    return F, y, g


def f1(y, p):
    tp = int((p & (y == 1)).sum())
    P = tp / max(p.sum(), 1)
    R = tp / max(y.sum(), 1)
    return (2 * P * R / (P + R) if P + R else 0.0), P, R


def main():
    F, y, g = load()
    z = F["spot_z"]
    ts = np.arange(1.0, 10.01, 0.25)
    rules = {
        "A 固定門檻": [(t, lambda t=t: z > t) for t in ts],
        "B 門檻+影像內前k名": [((t, k), lambda t=t, k=k: (z > t) & (F["rank"] <= k)) for t in ts for k in (1, 2, 3, 5)],
        "C 亮點或條狀": [(t, lambda t=t: (z > t) | (F["stripe"] == 1)) for t in ts],
    }
    print("{:<20}".format("方式") + "".join("{:>22}".format(x) for x in TEST_GROUPS) + "{:>12}".format("平均 F1"))
    summary = {}
    for name, cands in rules.items():
        cells, fs = [], []
        for gr in TEST_GROUPS:
            tr, te = g != gr, g == gr
            best = max(cands, key=lambda c: f1(y[tr], c[1]()[tr])[0])
            F1, P, R = f1(y[te], best[1]()[te])
            fs.append(F1)
            cells.append("{:.2f}({:.2f}/{:.2f})".format(F1, P, R))
        summary[name] = np.mean(fs)
        print("{:<20}".format(name) + "".join("{:>22}".format(c) for c in cells) + "{:>12.3f}".format(np.mean(fs)))
    # D：邏輯迴歸
    Xd = np.stack([F["spot_z"], F["delta"], F["hot_frac"]], 1)
    cells, fs = [], []
    for gr in TEST_GROUPS:
        tr, te = g != gr, g == gr
        sc = StandardScaler().fit(Xd[tr])
        m = LogisticRegression(class_weight="balanced", max_iter=1000).fit(sc.transform(Xd[tr]), y[tr])
        ptr, pte = m.predict_proba(sc.transform(Xd[tr]))[:, 1], m.predict_proba(sc.transform(Xd[te]))[:, 1]
        th = max(np.quantile(ptr, np.linspace(0.9, 0.9999, 200)), key=lambda t: f1(y[tr], ptr >= t)[0])
        F1, P, R = f1(y[te], pte >= th)
        fs.append(F1)
        cells.append("{:.2f}({:.2f}/{:.2f})".format(F1, P, R))
    summary["D 邏輯迴歸"] = np.mean(fs)
    print("{:<20}".format("D 邏輯迴歸") + "".join("{:>22}".format(c) for c in cells) + "{:>12.3f}".format(np.mean(fs)))
    print("\n格式：F1（P/R）。參數都在其他群組上挑。")


if __name__ == "__main__":
    main()
