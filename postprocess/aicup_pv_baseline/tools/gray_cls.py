# -*- coding: utf-8 -*-
"""灰階 IR 熱斑分類器（訓練集全是灰階，與灰階測試同領域）：模組含周圍 1.8 倍範圍拉正 112×176，ConvNeXt-Tiny。

    python tools/gray_cls.py logo      # 留一群組 G01–G04：每組的 AUC / 前 1.7% 精確率（對照物理規則 0.53）
    python tools/gray_cls.py final     # 全部訓練 3 個 seed → 測試灰階模組機率 outputs/gray_cls/test_prob.csv
"""
import argparse
import csv
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_color_cls import CH, CW, MEAN, STD, crop_matrix  # noqa: E402

OUT = "outputs/gray_cls"
SUB = r"D:\project\submissions\v31.json"
EPOCHS, SPE = 6, 12000


def log(m):
    os.makedirs(OUT, exist_ok=True)
    line = time.strftime("%m-%d %H:%M:%S ") + m
    print(line, flush=True)
    with open(f"{OUT}/log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def crops_train():
    p = f"{OUT}/train.npz"
    if os.path.exists(p):
        d = np.load(p)
        return d["X"], d["y"], d["g"]
    g_of = {r["frame_id"]: r["group"] for r in csv.DictReader(open("data/train_groups.csv", encoding="utf-8-sig"))}
    X, y, G = [], [], []
    for lp in sorted(glob.glob("data/train/IR/label/*.json")):
        s = os.path.basename(lp)[:-5]
        sh = [x for x in json.load(open(lp, encoding="utf-8"))["shapes"] if x["label"] in ("solar_panel", "hotspot") and len(x["points"]) >= 3]
        if len(sh) < 4:
            continue
        img = cv2.imread(f"data/train/IR/image/{s}.jpg", cv2.IMREAD_GRAYSCALE)
        for x in sh:
            pts = np.asarray(x["points"], np.float32)
            if len(pts) != 4:
                pts = cv2.boxPoints(cv2.minAreaRect(pts)).astype(np.float32)
            X.append(cv2.warpPerspective(img, crop_matrix(pts), (CW, CH), flags=cv2.INTER_LINEAR))
            y.append(int(x["label"] == "hotspot")); G.append(g_of.get(s, "?"))
    X, y, G = np.stack(X), np.array(y), np.array(G)
    os.makedirs(OUT, exist_ok=True)
    np.savez(p, X=X, y=y, g=G)
    return X, y, G


def to_t(g):
    x = np.repeat((g.astype(np.float32) / 255.0)[None], 3, 0)
    return torch.from_numpy((x - MEAN[:, None, None]) / STD[:, None, None])


def aug(g, rng):
    if rng.random() < 0.5:
        g = g[:, ::-1]
    if rng.random() < 0.5:
        g = g[::-1]
    g = np.ascontiguousarray(g).astype(np.float32)
    g = g * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20)           # 每張影像的自動色階不同
    if rng.random() < 0.4:
        g = 255 * np.clip(g / 255, 0, 1) ** rng.uniform(0.7, 1.4)
    g = np.clip(g, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        g = cv2.imdecode(cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 95))])[1], 0)
    return g


class DS(Dataset):
    def __init__(self, X, pos, neg, seed):
        self.X, self.pos, self.neg, self.seed, self.epoch = X, pos, neg, seed, 0

    def __len__(self):
        return SPE

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed * 1000003 + self.epoch * 100003 + i) & 0x7FFFFFFF)
        if rng.random() < 0.3:
            j, t = self.pos[rng.integers(len(self.pos))], 1.0
        else:
            j, t = self.neg[rng.integers(len(self.neg))], 0.0
        return to_t(aug(self.X[j], rng)), torch.tensor(t)


def model():
    import torchvision
    net = torchvision.models.convnext_tiny(weights=torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    net.classifier[2] = nn.Linear(net.classifier[2].in_features, 1)
    return net


def fit(X, pos, neg, seed):
    torch.manual_seed(seed)
    net = model().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.amp.GradScaler("cuda")
    lossf = nn.BCEWithLogitsLoss()
    ds = DS(X, pos, neg, seed)
    for ep in range(EPOCHS):
        ds.epoch = ep
        net.train()
        tot, n = 0.0, 0
        for xb, yb in DataLoader(ds, batch_size=64, num_workers=0):
            xb, yb = xb.cuda(), yb.cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = lossf(net(xb).squeeze(1), yb * 0.95 + 0.025)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item(); n += 1
        sched.step()
        log(f"seed{seed} epoch {ep + 1}/{EPOCHS} loss {tot / n:.4f}")
    return net


@torch.no_grad()
def predict(net, X, idx):
    net.eval()
    out = []
    for s in range(0, len(idx), 256):
        x = torch.stack([to_t(X[j]) for j in idx[s:s + 256]]).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            p = (torch.sigmoid(net(x)) + torch.sigmoid(net(torch.flip(x, [3]))) + torch.sigmoid(net(torch.flip(x, [2])))) / 3
        out.append(p.float().squeeze(1).cpu().numpy())
    return np.concatenate(out)


def logo():
    from sklearn.metrics import average_precision_score, roc_auc_score
    X, y, G = crops_train()
    log(f"灰階模組 {len(y)}，熱斑 {y.sum()}")
    for g in ("G01", "G02", "G03", "G04"):
        tr = G != g
        net = fit(X, np.where(tr & (y == 1))[0], np.where(tr & (y == 0))[0], 0)
        te = np.where(G == g)[0]
        p = predict(net, X, te)
        yt = y[te]
        k = max(1, int(len(te) * 0.017))
        prec = yt[np.argsort(-p)[:k]].mean()
        log(f"留 {g}：AUC {roc_auc_score(yt, p):.3f} AP {average_precision_score(yt, p):.3f} 前1.7%精確 {prec:.2f}（熱斑 {yt.sum()}/{len(te)}）")
        np.save(f"{OUT}/logo_{g}.npy", p)


def final():
    X, y, _ = crops_train()
    sub = json.load(open(SUB, encoding="utf-8"))
    Xt, meta = [], []
    for k in sorted(sub):
        if "/IR/" not in k or len(sub[k]) < 4:
            continue
        img = cv2.imdecode(np.fromfile("data/" + k, np.uint8), cv2.IMREAD_COLOR)
        px = img.astype(np.int16)
        if float((px.max(2) - px.min(2)).mean()) > 2.0:
            continue
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        for i, o in enumerate(sub[k]):
            pts = np.asarray(o["points"], np.float32)
            Xt.append(cv2.warpPerspective(g, crop_matrix(pts), (CW, CH), flags=cv2.INTER_LINEAR))
            meta.append((k, i))
    Xt = np.stack(Xt)
    ps = []
    for s in range(3):
        net = fit(X, np.where(y == 1)[0], np.where(y == 0)[0], s + 1)
        ps.append(predict(net, Xt, np.arange(len(Xt))))
    p = np.mean(ps, 0)
    with open(f"{OUT}/test_prob.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["key", "i", "prob"])
        for (k, i), v in zip(meta, p):
            w.writerow([k, i, f"{v:.6f}"])
    log(f"測試灰階模組 {len(p)} 完成")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("logo", "final"))
    a = ap.parse_args()
    logo() if a.mode == "logo" else final()
