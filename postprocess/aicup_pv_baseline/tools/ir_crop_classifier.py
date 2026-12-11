# -*- coding: utf-8 -*-
"""IR 模組裁切分類器：每片模組裁下來放大，判斷是否為 hotspot；用留一群組評估跨場景表現。

    python tools/ir_crop_classifier.py crops    # 由訓練集標註建立裁切資料（outputs/ir_crops/）
    python tools/ir_crop_classifier.py logo     # 留一群組（G01～G04 輪流測試）評估，並與只用 spot_z 比較
    python tools/ir_crop_classifier.py train    # 用全部訓練集訓練最終模型（outputs/ir_crops/model_all.pt）

輸入（3 通道，64×128，長邊朝下）：
  0. 模組裁切的亮度，依同張影像面板的中位數與 IQR 正規化（和鄰居比，不看絕對亮度）
  1. 同一裁切，模組自身的 min-max 正規化（看模組內部的熱區形狀）
  2. 模組多邊形遮罩（框內哪些像素屬於這片模組）
模型：torchvision ResNet-18（ImageNet 預訓練權重）微調；正負樣本以加權抽樣平衡。
"""
import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

H, W = 128, 64
OUT = "outputs/ir_crops"
TEST_GROUPS = ("G01", "G02", "G03", "G04")


def poly_mask(points, shape):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(points, np.float32)).astype(np.int32)], 1)
    return m


def crop_module(img, points, ref_med, ref_iqr):
    """沿模組最小外接旋轉矩形拉正裁切，長邊朝下，輸出 3×H×W float32"""
    pts = np.asarray(points, np.float32)
    rect = cv2.minAreaRect(pts)
    (cx, cy), (rw, rh), ang = rect
    if rw > rh:
        rw, rh, ang = rh, rw, ang + 90
    rw, rh = max(rw * 1.08, 4), max(rh * 1.08, 4)
    src = cv2.boxPoints(((cx, cy), (rw, rh), ang)).astype(np.float32)
    # boxPoints 順序：依角度；用透視轉換對到固定輸出矩形
    s = src[np.argsort(src[:, 1])]
    top = s[:2][np.argsort(s[:2, 0])]
    bot = s[2:][np.argsort(s[2:, 0])]
    src = np.array([top[0], top[1], bot[1], bot[0]], np.float32)
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    g = cv2.warpPerspective(img.astype(np.float32), M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    m = cv2.warpPerspective(poly_mask(points, img.shape).astype(np.float32), M, (W, H), flags=cv2.INTER_NEAREST)
    rel = np.clip((g - ref_med) / ref_iqr, -6, 12) / 6.0 * m
    v = g[m > 0]
    lo, hi = (np.percentile(v, 1), np.percentile(v, 99.5)) if len(v) > 10 else (0, 1)
    own = np.clip((g - lo) / max(hi - lo, 1.0), 0, 1) * m
    return np.stack([rel, own, m]).astype(np.float32)


def image_ref(img, objs):
    ref = np.zeros(img.shape, bool)
    for o in objs:
        if o["label"] == "solar_panel":
            ref |= poly_mask(o["points"], img.shape).astype(bool)
    if ref.sum() < 100:
        for o in objs:
            ref |= poly_mask(o["points"], img.shape).astype(bool)
    q1, med, q3 = np.percentile(img[ref], [25, 50, 75])
    return med, max(q3 - q1, 1.0)


def build_crops(train_root, groups_csv):
    with open(groups_csv, encoding="utf-8-sig") as f:
        g_of = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    X, y, grp, stem_l = [], [], [], []
    d = os.path.join(train_root, "IR", "label")
    for fn in sorted(os.listdir(d)):
        stem = fn[:-5]
        with open(os.path.join(d, fn), encoding="utf-8") as f:
            objs = [s for s in json.load(f)["shapes"] if s["label"] in ("solar_panel", "hotspot") and len(s["points"]) >= 3]
        if len(objs) < 3:
            continue
        img = cv2.imread(os.path.join(train_root, "IR", "image", stem + ".jpg"), cv2.IMREAD_GRAYSCALE)
        med, iqr = image_ref(img, objs)
        for o in objs:
            if poly_mask(o["points"], img.shape).sum() < 30:
                continue
            X.append(crop_module(img, o["points"], med, iqr))
            y.append(int(o["label"] == "hotspot"))
            grp.append(g_of.get(stem, "?"))
            stem_l.append(stem)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, "train_crops.npz"), X=np.array(X, np.float16), y=np.array(y), grp=np.array(grp), stem=np.array(stem_l))
    print("裁切 {} 片，熱斑 {}".format(len(y), sum(y)))


def make_model():
    import torchvision
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(m.fc.in_features, 1)
    return m


def augment(x):
    if torch.rand(1) < 0.5:
        x = torch.flip(x, [3])
    if torch.rand(1) < 0.5:
        x = torch.flip(x, [2])
    return x


def fit(X, y, epochs, device, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make_model().to(device)
    w = np.where(y == 1, 0.5 / max(y.sum(), 1), 0.5 / max((y == 0).sum(), 1))
    n = int(min(len(y), 12000))
    sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), num_samples=n, replacement=True)
    dl = DataLoader(TensorDataset(torch.from_numpy(X.astype(np.float32)), torch.from_numpy(y.astype(np.float32))),
                    batch_size=128, sampler=sampler)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epochs * len(dl))
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(epochs):
        for xb, yb in dl:
            xb, yb = augment(xb.to(device)), yb.to(device)
            loss = loss_fn(model(xb).squeeze(1), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return model


@torch.no_grad()
def predict(model, X, device):
    model.eval()
    out = []
    for i in range(0, len(X), 512):
        xb = torch.from_numpy(X[i:i + 512].astype(np.float32)).to(device)
        out.append(((torch.sigmoid(model(xb)) + torch.sigmoid(model(torch.flip(xb, [3])))) / 2).squeeze(1).cpu().numpy())
    return np.concatenate(out)


def logo(device, epochs):
    d = np.load(os.path.join(OUT, "train_crops.npz"))
    X, y, grp = d["X"], d["y"], d["grp"]
    feats = {}
    with open("outputs/hotspot_logo/module_features.csv", encoding="utf-8-sig") as f:
        spot = np.array([float(r["spot_z"]) for r in csv.DictReader(f)])
    if len(spot) != len(y):
        print("注意：spot_z 筆數 {} 與裁切 {} 不同，略過 spot_z 對照".format(len(spot), len(y)))
        spot = None
    rows = []
    for g in TEST_GROUPS:
        tr, te = grp != g, grp == g
        model = fit(X[tr], y[tr], epochs, device)
        p = predict(model, X[te], device)
        # 門檻：訓練群組上的預測機率中，讓訓練群組 F1 最高者（簡化：以訓練集機率估）
        ptr = predict(model, X[tr], device)
        ths = np.unique(np.quantile(ptr, np.linspace(0.9, 0.99999, 300)))
        def f1(yt, pr):
            tp = int((pr & (yt == 1)).sum()); P = tp / max(pr.sum(), 1); R = tp / max(yt.sum(), 1)
            return 2 * P * R / (P + R) if P + R else 0.0, P, R
        thr = max(ths, key=lambda t: f1(y[tr], ptr >= t)[0])
        F, P, R = f1(y[te], p >= thr)
        auc = roc_auc_score(y[te], p)
        s_auc = roc_auc_score(y[te], spot[te]) if spot is not None else float("nan")
        print("{}  熱斑 {:3d}  分類器 AUC {:.3f} F1 {:.3f} (P {:.3f} R {:.3f})  | 只用 spot_z AUC {:.3f}".format(g, int(y[te].sum()), auc, F, P, R, s_auc), flush=True)
        rows.append({"群組": g, "熱斑數": int(y[te].sum()), "分類器AUC": round(auc, 3), "F1": round(F, 3), "P": round(P, 3), "R": round(R, 3), "spot_z_AUC": round(s_auc, 3)})
    with open(os.path.join(OUT, "logo_crop_results.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["crops", "logo", "train"])
    ap.add_argument("--train-root", default="data/train")
    ap.add_argument("--groups", default="data/train_groups.csv")
    ap.add_argument("--epochs", type=int, default=4)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.step == "crops":
        build_crops(args.train_root, args.groups)
    elif args.step == "logo":
        logo(device, args.epochs)
    else:
        d = np.load(os.path.join(OUT, "train_crops.npz"))
        model = fit(d["X"], d["y"], args.epochs, device)
        torch.save(model.state_dict(), os.path.join(OUT, "model_all.pt"))
        print("已存", os.path.join(OUT, "model_all.pt"))


if __name__ == "__main__":
    main()
