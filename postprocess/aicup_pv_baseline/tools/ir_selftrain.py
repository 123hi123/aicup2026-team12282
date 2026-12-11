# -*- coding: utf-8 -*-
"""偽彩色 IR 熱斑自我訓練（全自動、無人工標註）：以 v20 白點分數的高信心結果當偽標籤，
在真實偽彩色測試模組上交叉訓練 ConvNeXt-Tiny，輸出 out-of-fold 機率。

    python tools/ir_selftrain.py

偽標籤：白點分數（v20 union）前 300 名 = 熱斑；排名後 60% = 正常；中間不使用。
交叉擬合：以相鄰畫面（ORB/RANSAC）連通的影像為同一場景，場景分成 5 份；每份由其他 4 份訓練的模型預測。
輸出：outputs/ir_self/oof.csv（stem, i, union, oof）
"""
import csv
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
from frame_vote import neighbours  # noqa: E402
from train_color_cls import CH, CW, MEAN, STD, crop_matrix  # noqa: E402

OUT = "outputs/ir_self"
SUB = r"D:\project\submissions\v6_demote_both.json"
N_POS, NEG_PCT, FOLDS, EPOCHS = 300, 0.60, 5, 6


def log(m):
    os.makedirs(OUT, exist_ok=True)
    line = time.strftime("%m-%d %H:%M:%S ") + m
    print(line, flush=True)
    with open(f"{OUT}/log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def to_t(im):
    rgb = im[:, :, ::-1].astype(np.float32) / 255.0
    return torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1).copy())


def aug(im, rng):
    if rng.random() < 0.5:
        im = im[:, ::-1]
    if rng.random() < 0.5:
        im = im[::-1]
    im = np.ascontiguousarray(im)
    if rng.random() < 0.4:   # 只做輕微壓縮與模糊，不改色相（顏色代表溫度）
        im = cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 95))])[1], 1)
    if rng.random() < 0.2:
        im = cv2.GaussianBlur(im, (0, 0), rng.uniform(0.4, 1.0))
    return im


class DS(Dataset):
    def __init__(self, X, pos, neg, n, seed):
        self.X, self.pos, self.neg, self.n, self.seed, self.epoch = X, pos, neg, n, seed, 0

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed * 1000003 + self.epoch * 100003 + i) & 0x7FFFFFFF)
        if rng.random() < 0.3:
            j, y = self.pos[rng.integers(len(self.pos))], 1.0
        else:
            j, y = self.neg[rng.integers(len(self.neg))], 0.0
        return to_t(aug(self.X[j], rng)), torch.tensor(y)


def model():
    import torchvision
    net = torchvision.models.convnext_tiny(weights=torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    net.classifier[2] = nn.Linear(net.classifier[2].in_features, 1)
    return net


@torch.no_grad()
def predict(net, X, idx):
    net.eval()
    out = []
    for s in range(0, len(idx), 128):
        x = torch.stack([to_t(X[j]) for j in idx[s:s + 128]]).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            p = (torch.sigmoid(net(x)) + torch.sigmoid(net(torch.flip(x, [3]))) + torch.sigmoid(net(torch.flip(x, [2])))) / 3
        out.append(p.float().squeeze(1).cpu().numpy())
    return np.concatenate(out)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = list(csv.DictReader(open("outputs/color_blob/test_modules.csv", encoding="utf-8")))
    num = lambda k: np.array([float(r[k]) if r[k] not in ("", "nan") else -1e9 for r in rows])  # noqa: E731
    pct = lambda x: x.argsort().argsort() / len(x)  # noqa: E731
    u = np.maximum(pct(num("peak")), pct((pct(num("wpeak")) + pct(num("wpeak_k"))) / 2))
    sub = json.load(open(SUB, encoding="utf-8"))

    cpath = f"{OUT}/crops.npy"
    if not os.path.exists(cpath):
        X, cache = [], {}
        for r in rows:
            s = r["stem"]
            if s not in cache:
                cache = {s: cv2.imdecode(np.fromfile(f"data/test/IR/image/{s}.jpg", np.uint8), cv2.IMREAD_COLOR)}
            pts = np.asarray(sub[f"test/IR/image/{s}.jpg"][int(r["i"])]["points"], np.float32)
            if len(pts) == 2:
                (x0, y0), (x1, y1) = pts
                pts = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
            X.append(cv2.warpPerspective(cache[s], crop_matrix(pts), (CW, CH), flags=cv2.INTER_LINEAR))
        np.save(cpath, np.stack(X))
    X = np.load(cpath)
    log(f"彩色模組 {len(X)}")

    # 場景分組：相鄰畫面連通 → 同一場景
    stems = sorted({r["stem"] for r in rows})
    nb = neighbours("data/test/IR/image")
    parent = {s: s for s in stems}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, lst in nb.items():
        for b, _ in lst:
            if a in parent and b in parent:
                parent[find(a)] = find(b)
    comps = {}
    for s in stems:
        comps.setdefault(find(s), []).append(s)
    # 大場景依相鄰關係做 BFS 排序後，切成每 10 張一塊（塊內近重複畫面不分開），再平均分到各份
    adj = {s: set() for s in stems}
    for a, lst in nb.items():
        for b, _ in lst:
            if a in adj and b in adj:
                adj[a].add(b); adj[b].add(a)
    blocks = []
    for c in comps.values():
        if len(c) <= 10:
            blocks.append(c)
            continue
        seen, order_c = set(), []
        for start in sorted(c):
            if start in seen:
                continue
            q = [start]; seen.add(start)
            while q:
                x = q.pop(0); order_c.append(x)
                for y in sorted(adj[x]):
                    if y not in seen:
                        seen.add(y); q.append(y)
        blocks += [order_c[i:i + 10] for i in range(0, len(order_c), 10)]
    nmod = {}
    for r in rows:
        nmod[r["stem"]] = nmod.get(r["stem"], 0) + 1
    sizes = sorted(blocks, key=lambda b: -sum(nmod.get(s, 0) for s in b))
    fold_of, load = {}, [0] * FOLDS
    for c in sizes:
        k = int(np.argmin(load))
        for s in c:
            fold_of[s] = k
        load[k] += sum(nmod.get(s, 0) for s in c)
    fold = np.array([fold_of[r["stem"]] for r in rows])
    log(f"場景 {len(comps)} 個（最大 {len(sizes[0])} 張）；各份模組數 {load}")

    order = np.argsort(-u)
    pos_all = set(order[:N_POS].tolist())
    neg_all = set(np.where(pct(u) < NEG_PCT)[0].tolist())
    oof = np.zeros(len(X), np.float32)
    for k in range(FOLDS):
        tr = fold != k
        pos = np.array([j for j in np.where(tr)[0] if j in pos_all])
        neg = np.array([j for j in np.where(tr)[0] if j in neg_all])
        torch.manual_seed(k)
        net = model().cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.05)
        scaler = torch.amp.GradScaler("cuda")
        lossf = nn.BCEWithLogitsLoss()
        ds = DS(X, pos, neg, 8000, k)
        for ep in range(EPOCHS):
            ds.epoch = ep
            net.train()
            tot, nb_ = 0.0, 0
            for xb, yb in DataLoader(ds, batch_size=64, num_workers=0):
                xb, yb = xb.cuda(), yb.cuda()
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = lossf(net(xb).squeeze(1), yb * 0.9 + 0.05)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                tot += loss.item(); nb_ += 1
            log(f"第 {k + 1}/{FOLDS} 份 epoch {ep + 1}/{EPOCHS} loss {tot / nb_:.4f}（偽熱斑 {len(pos)}、偽正常 {len(neg)}）")
        te = np.where(fold == k)[0]
        oof[te] = predict(net, X, te)
        # 檢查：留出這份裡，偽熱斑 vs 偽正常 的分辨能力（只是一致性，不是真實準確度）
        from sklearn.metrics import roc_auc_score
        lab = np.array([1 if j in pos_all else (0 if j in neg_all else -1) for j in te])
        if (lab == 1).any() and (lab == 0).any():
            log(f"第 {k + 1} 份留出：偽標籤一致性 AUC {roc_auc_score(lab[lab >= 0], oof[te][lab >= 0]):.3f}")
    with open(f"{OUT}/oof.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["stem", "i", "union", "oof"])
        for r, a, b in zip(rows, u, oof):
            w.writerow([r["stem"], r["i"], f"{a:.6f}", f"{b:.6f}"])
    log("完成 oof.csv")


if __name__ == "__main__":
    main()
