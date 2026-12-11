# -*- coding: utf-8 -*-
"""把 IR 對齊到同名 EO（訓練集），再看 IR 熱斑模組在 EO 上是否看得到異常。

    python tools/eo_ir_align.py --root data/train --groups data/train_groups.csv --out outputs/eo_ir

對齊：兩張影像的非黑區（陣列遮罩）做 ECC 仿射對齊，嘗試 原樣 / 左右翻 / 上下翻 / 旋轉180 與數個尺度，
      取相關係數最高者。品質＝IR 模組多邊形轉到 EO 後，與 EO 模組標註的最佳 IoU 中位數。
EO 特徵（每片 IR 模組投影到 EO 的區域，與同張其他模組做 robust z）：
  white_z  亮白小點面積（> 模組中位數 + 4·MAD 的比例） → 鳥糞、反光
  dark_z   暗塊面積（< 中位數 − 4·MAD）                → 遮蔽、燒焦
  std_z    灰階標準差                                  → 不均勻
  lap_z    拉普拉斯能量                                → 細紋、破裂
  col_z    與模組平均色的最大色差                       → 落葉、髒污
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np
from shapely.geometry import Polygon
from sklearn.metrics import roc_auc_score

SM = 4  # EO 以 1/4 尺寸對齊


def read(p, flag=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(p, np.uint8), flag)


def shapes(p, labels):
    with open(p, encoding="utf-8") as f:
        return [s for s in json.load(f)["shapes"] if s["label"] in labels and len(s["points"]) >= 3]


def mask_of(img):
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    m = (g > 10).astype(np.float32)
    return cv2.GaussianBlur(m, (0, 0), 3)


def flip_mat(kind, w, h):
    return {"none": np.array([[1, 0, 0], [0, 1, 0]], np.float32),
            "lr": np.array([[-1, 0, w - 1], [0, 1, 0]], np.float32),
            "ud": np.array([[1, 0, 0], [0, -1, h - 1]], np.float32),
            "rot": np.array([[-1, 0, w - 1], [0, -1, h - 1]], np.float32)}[kind]


def align(eo, ir):
    """回傳 3x3 矩陣 A：IR 座標 → EO 原尺寸座標，以及相關係數。"""
    t = mask_of(cv2.resize(eo, (eo.shape[1] // SM, eo.shape[0] // SM), interpolation=cv2.INTER_AREA))
    src = mask_of(ir)
    th, tw = t.shape
    ih, iw = src.shape
    best = (-1, None)
    for kind in ("none", "lr", "ud", "rot"):
        F = np.vstack([flip_mat(kind, iw, ih), [0, 0, 1]])
        for sc in (0.8, 1.0, 1.25, 1.5):
            k = th / ih * sc  # IR px → EO small px
            S = np.array([[k, 0, (tw - iw * k) / 2], [0, k, (th - ih * k) / 2], [0, 0, 1]], np.float32)
            M0 = S @ F  # IR → EO small
            W = np.linalg.inv(M0)[:2].astype(np.float32)  # ECC 要 template(EO) → input(IR)
            try:
                cc, W = cv2.findTransformECC(t, src, W, cv2.MOTION_AFFINE,
                                             (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5), None, 5)
            except cv2.error:
                continue
            if cc > best[0]:
                A = np.linalg.inv(np.vstack([W, [0, 0, 1]]))  # IR → EO small
                best = (cc, np.diag([SM, SM, 1]).astype(np.float64) @ A, kind)
    return best


def warp_pts(pts, A):
    p = np.hstack([np.asarray(pts, np.float64), np.ones((len(pts), 1))]) @ A.T
    return p[:, :2]


def pg(pts):
    p = Polygon(pts)
    return p if p.is_valid else p.buffer(0)


def robust_z(a):
    a = np.asarray(a, float)
    med = np.nanmedian(a)
    return (a - med) / max(np.nanmedian(np.abs(a - med)) * 1.4826, 1e-6)


def eo_feats(eo, pts):
    g = cv2.cvtColor(eo, cv2.COLOR_BGR2GRAY)
    m = np.zeros(g.shape, np.uint8)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    k = cv2.erode(m, np.ones((5, 5), np.uint8)) > 0
    if k.sum() < 200:
        return None
    v = g[k].astype(np.float32)
    med = np.median(v)
    mad = max(np.median(np.abs(v - med)) * 1.4826, 2.0)
    lap = np.abs(cv2.Laplacian(g, cv2.CV_32F))[k]
    lab = cv2.cvtColor(eo, cv2.COLOR_BGR2LAB)[k].astype(np.float32)
    cd = np.linalg.norm(lab[:, 1:] - np.median(lab[:, 1:], 0), axis=1)
    return dict(white=float((v > med + 4 * mad).mean()), dark=float((v < med - 4 * mad).mean()),
                std=float(v.std()), lap=float(lap.mean()), col=float(np.percentile(cd, 99)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/train")
    ap.add_argument("--groups", default="data/train_groups.csv")
    ap.add_argument("--out", default="outputs/eo_ir")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    with open(args.groups, encoding="utf-8-sig") as f:
        g_of = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    stems = sorted(f[:-5] for f in os.listdir(os.path.join(args.root, "IR", "label")))
    hot_stems = [s for s in stems if any(x["label"] == "hotspot" for x in shapes(os.path.join(args.root, "IR", "label", s + ".json"), ("hotspot",)))]
    rest = [s for s in stems if s not in set(hot_stems) and g_of.get(s) in ("G01", "G02", "G03", "G04")]
    rng = np.random.default_rng(0)
    todo = hot_stems + list(rng.choice(rest, min(len(rest), 150), replace=False))
    if args.limit:
        todo = todo[: args.limit]
    rows, al = [], []
    for s in todo:
        eo = read(os.path.join(args.root, "EO", "image", s + ".jpg"))
        ir = read(os.path.join(args.root, "IR", "image", s + ".jpg"), cv2.IMREAD_GRAYSCALE)
        cc, A, kind = align(eo, ir)
        if A is None:
            continue
        irm = shapes(os.path.join(args.root, "IR", "label", s + ".json"), ("solar_panel", "hotspot"))
        eom = [pg(x["points"]) for x in shapes(os.path.join(args.root, "EO", "label", s + ".json"), ("solar_panel", "crack"))]
        ious = []
        feats = []
        for x in irm:
            w = warp_pts(x["points"], A)
            p = pg(w)
            if eom:
                ious.append(max((p.intersection(q).area / max(p.union(q).area, 1e-6)) for q in eom))
            feats.append((x, eo_feats(eo, w)))
        q = float(np.median(ious)) if ious else float("nan")
        al.append((s, g_of.get(s), kind, cc, q))
        good = [(x, f) for x, f in feats if f]
        if len(good) < 4:
            continue
        cols = ("white", "dark", "std", "lap", "col")
        Z = {c: robust_z([f[c] for _, f in good]) for c in cols}
        for i, (x, f) in enumerate(good):
            rows.append(dict(stem=s, group=g_of.get(s), y=int(x["label"] == "hotspot"), align_iou=q,
                             **{c + "_z": float(Z[c][i]) for c in cols}))
    with open(os.path.join(args.out, "align.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["stem", "group", "flip", "ecc", "module_iou"]); w.writerows(al)
    with open(os.path.join(args.out, "eo_feats.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    a = np.array([r[4] for r in al], float)
    from collections import Counter
    print(f"對齊 {len(al)} 對；翻轉方式 {Counter(r[2] for r in al)}；模組 IoU 中位數 {np.nanmedian(a):.2f}，IoU>0.5 的比例 {np.nanmean(a > 0.5):.2f}")
    for g in ("G01", "G02", "G03", "G04"):
        b = np.array([r[4] for r in al if r[1] == g], float)
        if b.size:
            print(f"  {g}: {b.size} 對, 模組 IoU 中位數 {np.nanmedian(b):.2f}")
    import pandas as pd
    d = pd.DataFrame(rows)
    d = d[d.align_iou > 0.5]
    print(f"\n對齊良好的模組 {len(d)}（熱斑 {d.y.sum()}）  AUC（>0.5 代表熱斑在 EO 上該特徵較大）")
    for c in ("white_z", "dark_z", "std_z", "lap_z", "col_z"):
        parts = []
        for g in ("G01", "G02", "G03", "G04"):
            k = d.group == g
            if k.sum() and 0 < d.y[k].sum() < k.sum():
                parts.append(f"{g} {roc_auc_score(d.y[k], d[c][k]):.3f}")
        print(f"  {c:8s} 全部 {roc_auc_score(d.y, d[c]):.3f}  " + "  ".join(parts))


if __name__ == "__main__":
    main()
