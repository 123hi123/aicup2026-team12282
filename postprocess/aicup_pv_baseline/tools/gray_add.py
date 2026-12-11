# -*- coding: utf-8 -*-
"""灰階 IR 熱斑「只加不刪」：(1) 相鄰畫面多數判熱斑 → 補；(2) 物理規則排名前 FRAC 的新增。原有熱斑一律保留。

    python tools/gray_add.py --sub in.json --out out.json [--frac 0.005]

(1) 相鄰畫面：灰階 IR 之間 ORB/RANSAC 單應性（eo_crack_vote.neighbours，縮 1/2）；投票只看原檔的標籤。
(2) 分數：P99.5 亮點與模組內峰值各自和最近 8 片比的 robust z，排名平均；訓練集前 0.5% 精確 0.74。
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
from eo_crack_vote import match_label, neighbours  # noqa: E402

FALLBACK = "推測係電池片內部微裂或接觸電阻上升，於運轉時形成異常溫升。"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frac", type=float, default=0.005)
    a = ap.parse_args()
    src = json.load(open(a.sub, encoding="utf-8"))
    sub = json.loads(json.dumps(src))
    gray = {}
    for k in sorted(src):
        if "/IR/" not in k:
            continue
        img = cv2.imdecode(np.fromfile("data/" + k, np.uint8), cv2.IMREAD_COLOR)
        px = img.astype(np.int16)
        if float((px.max(2) - px.min(2)).mean()) <= 2.0:
            gray[os.path.basename(k)[:-4]] = k
    n = collections.Counter()
    # (1) 相鄰畫面補熱斑（只看原檔標籤）
    nb = neighbours("data/test/IR/image", sorted(gray))
    for s, k in gray.items():
        for i, o in enumerate(src[k]):
            if o["label"] != "solar_panel":
                continue
            hot, panel, reason = 0, 0, None
            for b, H in nb[s]:
                q = match_label(o, H, src[gray[b]])
                if q is None:
                    continue
                if q["label"] == "hotspot":
                    hot += 1; reason = reason or q.get("reason")
                else:
                    panel += 1
            if hot > panel and reason:
                sub[k][i] = {"label": "hotspot", "points": o["points"], "reason": reason}
                n["相鄰畫面補熱斑"] += 1
    # (2) 物理規則前 FRAC 新增
    recs = []
    for s, k in gray.items():
        if len(src[k]) < 4:
            continue
        g = cv2.cvtColor(cv2.imdecode(np.fromfile("data/" + k, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY)
        spot, peak, cents = [], [], []
        for o in src[k]:
            p = pts_of(o["points"])
            m = np.zeros(g.shape, np.uint8)
            cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
            m = cv2.erode(m, np.ones((5, 5), np.uint8)) > 0
            cents.append(p.mean(0))
            if m.sum() < 30:
                spot.append(np.nan); peak.append(np.nan); continue
            v = g[m].astype(np.float32)
            spot.append(np.percentile(v, 99.5)); peak.append(np.percentile(v, 99.5) - np.median(v))
        sk, pk = knn_z(spot, np.array(cents)), knn_z(peak, np.array(cents))
        for i, (x, y) in enumerate(zip(sk, pk)):
            recs.append((k, i, -1e9 if np.isnan(x) else x, -1e9 if np.isnan(y) else y))
    pct = lambda x: x.argsort().argsort() / len(x)  # noqa: E731
    sc = (pct(np.array([r[2] for r in recs])) + pct(np.array([r[3] for r in recs]))) / 2
    for j in np.argsort(-sc)[:int(round(len(recs) * a.frac))]:
        k, i = recs[j][0], recs[j][1]
        if sub[k][i]["label"] == "hotspot":
            n["前段本來就是熱斑"] += 1
            continue
        rs = collections.Counter(o.get("reason") for o in src[k] if o["label"] == "hotspot" and o.get("reason"))
        sub[k][i] = {"label": "hotspot", "points": sub[k][i]["points"], "reason": rs.most_common(1)[0][0] if rs else FALLBACK}
        n["物理規則新增"] += 1
    removed = sum(1 for k in src for o1, o2 in zip(src[k], sub[k]) if o1["label"] == "hotspot" and o2["label"] != "hotspot")
    json.dump(sub, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, allow_nan=False)
    print(f"灰階 IR {len(gray)} 張；{dict(n)}；被移除的原熱斑 {removed}（必須是 0）→ {a.out}")


if __name__ == "__main__":
    main()
