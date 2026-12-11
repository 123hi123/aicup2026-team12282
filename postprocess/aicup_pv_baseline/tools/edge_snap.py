# -*- coding: utf-8 -*-
"""框邊貼合（edge snapping）：把每個框的四條邊各自移到影像中最強的模組邊界線上，得到四角任意的四邊形。

    python tools/edge_snap.py eval --pred outputs/spot_rule/val_z5.json         # 驗證集 G01/G03：貼合前後的 F1
    python tools/edge_snap.py apply --sub in.json --out out.json                # 套到測試提交檔（只改座標，不改標籤）

每條邊用兩端點沿法線各自位移 d0、d1（範圍 ±R，R = 邊垂直方向長度的 FRAC 倍，上限 RMAX，像素步長 1）→ 可平移也可微旋轉；
分數 = 邊上取樣點（中間 80%）的法向梯度絕對值平均（Sobel，先輕微模糊）。四條新線兩兩相交得新四角。
--iters 重複貼合幾次；--shrink 最後一次把每條邊往內移幾像素（修正系統性外偏）。
若新四邊形不合理（面積變化 > 25% 或非凸），保留原框。
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FRAC, RMAX, NS = 0.12, 20, 40


def order_quad(p):
    p = np.asarray(p, float)
    c = p.mean(0)
    a = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])
    p = p[np.argsort(a)]
    s = np.argmin(p.sum(1))
    return np.roll(p, -s, 0)  # 從左上開始、順時針（影像座標）


def grad_img(gray):
    g = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0)
    return cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)


def line_intersect(p1, p2, p3, p4):
    d1, d2 = p2 - p1, p4 - p3
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-9:
        return None
    t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / den
    return p1 + t * d1


def snap(gx, gy, quad, frac=FRAC, rmax=RMAX, shrink=0.0):
    if len(quad) != 4:
        return None
    q = order_quad(quad)
    c = q.mean(0)
    new_lines = []
    for e in range(4):
        a, b = q[e], q[(e + 1) % 4]
        d = b - a
        L = np.linalg.norm(d)
        if L < 4:
            return None
        u = d / L
        n = np.array([-u[1], u[0]])
        if np.dot(n, (a + b) / 2 - c) < 0:
            n = -n  # 外法線
        other = np.linalg.norm(q[(e + 2) % 4] - q[(e + 1) % 4])
        R = int(max(2, min(rmax, round(frac * other))))
        ts = np.linspace(0.1, 0.9, NS)
        offs = np.arange(-R, R + 1)
        # 取樣：d0 在 a 端、d1 在 b 端，點位 = a + t d + ((1-t) d0 + t d1) n
        D0, D1 = np.meshgrid(offs, offs, indexing="ij")
        sh = (1 - ts)[None, None, :] * D0[..., None] + ts[None, None, :] * D1[..., None]
        px = a[0] + ts * d[0] + sh * n[0]
        py = a[1] + ts * d[1] + sh * n[1]
        vx = map_coordinates(gx, [py.ravel(), px.ravel()], order=1, mode="nearest").reshape(px.shape)
        vy = map_coordinates(gy, [py.ravel(), px.ravel()], order=1, mode="nearest").reshape(px.shape)
        s = np.abs(vx * n[0] + vy * n[1]).mean(-1)
        i, j = np.unravel_index(np.argmax(s), s.shape)
        new_lines.append((a + (offs[i] - shrink) * n, b + (offs[j] - shrink) * n))
    pts = []
    for e in range(4):  # new_lines[e-1] ∩ new_lines[e] 是第 e 個角
        p = line_intersect(*new_lines[e - 1], *new_lines[e])
        if p is None:
            return None
        pts.append(p)
    pts = np.array(pts)
    a0 = cv2.contourArea(q.astype(np.float32))
    a1 = cv2.contourArea(pts.astype(np.float32))
    if a0 <= 0 or abs(a1 / a0 - 1) > 0.25 or not cv2.isContourConvex(pts.astype(np.float32)):
        return None
    return pts


def snap_objs(gray, objs, iters=1, shrink=0.0, **kw):
    gx, gy = grad_img(gray)
    out, n = [], 0
    for o in objs:
        r, ok = np.asarray(o["points"], float), False
        for it in range(iters):
            nr = snap(gx, gy, r, shrink=shrink if it == iters - 1 else 0.0, **kw)
            if nr is None:
                break
            r, ok = nr, True
        if not ok:
            out.append(o)
        else:
            out.append(dict(o, points=[[float(x), float(y)] for x, y in r])); n += 1
    return out, n


def read_gray(path):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def eval_mode(a):
    from local_score import load, score_tiou
    gt = load("outputs/val_split/gt.json")
    raw = json.load(open(a.pred, encoding="utf-8"))
    snapped = {}
    for k, objs in raw.items():
        objs = [o for o in (objs["objects"] if isinstance(objs, dict) else objs) if o.get("conf", 1) >= a.conf]
        mod, stem = k.split("/")[1], os.path.basename(k)[:-4]
        g = read_gray(f"data/train/{mod}/image/{stem}.jpg")
        snapped[k], _ = snap_objs(g, objs, frac=a.frac, rmax=a.rmax, iters=a.iters, shrink=a.shrink)
    tmp = a.pred + ".snap.json"
    json.dump(snapped, open(tmp, "w", encoding="utf-8"))
    for name, path in (("原框", a.pred), ("貼合後", tmp)):
        d = load(path)
        for mod in ("EO", "IR"):
            g = {k: v for k, v in gt.items() if k[0] == mod}
            p = {k: [o for o in v if o["poly"] is not None and o.get("conf", 1) >= a.conf] for k, v in d.items() if k[0] == mod}
            if not any(p.values()):
                continue
            f, per = score_tiou(g, p)
            print(f"{name} {mod}: " + "  ".join(f"{c} {per[c][0]:.4f}" for c in per if per[c][3] or per[c][2]))


def apply_mode(a):
    sub = json.load(open(a.sub, encoding="utf-8"))
    out, tot, ch = {}, 0, 0
    for k, objs in sub.items():
        g = read_gray(os.path.join("data", k))
        out[k], n = snap_objs(g, objs, frac=a.frac, rmax=a.rmax, iters=a.iters, shrink=a.shrink)
        tot += len(objs); ch += n
    for k in sub:
        assert [o["label"] for o in sub[k]] == [o["label"] for o in out[k]]
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"貼合 {ch}/{tot} 個框 → {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("eval", "apply"))
    ap.add_argument("--pred")
    ap.add_argument("--sub")
    ap.add_argument("--out")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--frac", type=float, default=FRAC)
    ap.add_argument("--rmax", type=int, default=RMAX)
    ap.add_argument("--iters", type=int, default=1)
    ap.add_argument("--shrink", type=float, default=0.0)
    a = ap.parse_args()
    eval_mode(a) if a.mode == "eval" else apply_mode(a)
