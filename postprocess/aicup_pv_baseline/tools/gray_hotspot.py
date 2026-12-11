# -*- coding: utf-8 -*-
"""灰階 IR 熱斑重新挑選：模組 P99.5 亮點、模組內峰值（P99.5 − 中位數）各自與最近 8 片模組比的 robust z，
兩者排名平均後，全部灰階測試模組一起取前 FRAC（預設 1.7% = 訓練集熱斑比例）當熱斑，其餘改回 solar_panel。

    python tools/gray_hotspot.py --sub v31.json --out v32.json

訓練集灰階（26,562 片，熱斑 444）：前 1.7% 精確 0.53、召回 0.54（前 1% 精確 0.66）。
只動灰階 IR；偽彩色 IR、EO、框座標都不動。reason：該圖原有熱斑最常見句子，否則用單點熱點句。
"""
import argparse
import collections
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from color_blob import pts_of  # noqa: E402
from color_learn import knn_z  # noqa: E402

FALLBACK = "推測係電池片內部微裂或接觸電阻上升，於運轉時形成異常溫升。"


def is_color(img):
    px = img.astype(np.int16)
    return float((px.max(2) - px.min(2)).mean()) > 2.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frac", type=float, default=0.017)
    a = ap.parse_args()
    sub = json.load(open(a.sub, encoding="utf-8"))
    recs = []   # (key, i, score_spot_k, score_peak_k)
    for k in sorted(sub):
        if "/IR/" not in k:
            continue
        img = cv2.imdecode(np.fromfile("data/" + k, np.uint8), cv2.IMREAD_COLOR)
        if is_color(img) or len(sub[k]) < 4:
            continue
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        spot, peak, cents = [], [], []
        for o in sub[k]:
            p = pts_of(o["points"])
            m = np.zeros(g.shape, np.uint8)
            cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
            m = cv2.erode(m, np.ones((5, 5), np.uint8)) > 0
            cents.append(p.mean(0))
            if m.sum() < 30:
                spot.append(np.nan); peak.append(np.nan)
                continue
            v = g[m].astype(np.float32)
            spot.append(np.percentile(v, 99.5)); peak.append(np.percentile(v, 99.5) - np.median(v))
        sk, pk = knn_z(spot, np.array(cents)), knn_z(peak, np.array(cents))
        for i, (x, y) in enumerate(zip(sk, pk)):
            recs.append((k, i, -1e9 if np.isnan(x) else x, -1e9 if np.isnan(y) else y))
    s = np.array([r[2] for r in recs]); p = np.array([r[3] for r in recs])
    pct = lambda x: x.argsort().argsort() / len(x)  # noqa: E731
    score = (pct(s) + pct(p)) / 2
    n_sel = int(round(len(recs) * a.frac))
    top = {(recs[j][0], recs[j][1]) for j in np.argsort(-score)[:n_sel]}
    keys = {r[0] for r in recs}
    n = collections.Counter()
    for k in keys:
        objs = sub[k]
        rs = collections.Counter(o.get("reason") for o in objs if o["label"] == "hotspot" and o.get("reason"))
        reason = rs.most_common(1)[0][0] if rs else FALLBACK
        for i, o in enumerate(objs):
            want = (k, i) in top
            if o["label"] == "hotspot" and not want:
                objs[i] = {"label": "solar_panel", "points": o["points"]}; n["原熱斑改回正常"] += 1
            elif o["label"] == "hotspot":
                n["原熱斑保留"] += 1
            elif want:
                objs[i] = {"label": "hotspot", "points": o["points"], "reason": reason}; n["正常改成熱斑"] += 1
    json.dump(sub, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, allow_nan=False)
    print(f"灰階 IR {len(keys)} 張、模組 {len(recs)}；挑 {n_sel} 片：{dict(n)} → {a.out}")


if __name__ == "__main__":
    main()
