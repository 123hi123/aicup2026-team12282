# -*- coding: utf-8 -*-
"""EO 裂紋自我訓練（全自動、無人工標註）：測試集偽標籤 + 訓練集真實標註混合，交叉擬合 ConvNeXt-Tiny。

    python tools/eo_selftrain.py

偽標籤（測試 EO）：v29 融合排名（160 + 224 ConvNeXt 平均）前 150 = 裂紋；排名後 70% = 正常；其餘不用。
訓練樣本：正樣本從「訓練集真實裂紋 352 + 訓練份內的偽裂紋」抽；負樣本從「訓練集正常 + 訓練份內的偽正常」抽；另加 30% 合成裂紋。
交叉擬合：測試 EO 依相鄰畫面分場景，大場景切成 10 張一塊，分 5 份；每份由其他 4 份（加全部訓練集）訓練的模型預測。
輸出：outputs/eo_self/oof.csv（key, i, base, oof）
"""
import csv
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eo_crack_cls import aug, synth_crack, to_t  # noqa: E402
from eo_crack_vote import neighbours  # noqa: E402

OUT = "outputs/eo_self"
N_POS, NEG_PCT, FOLDS, EPOCHS, SPE = 150, 0.70, 5, 5, 12000
SEED = r"D:\project\submissions\v43.json"   # 與 v20 同框序；裂紋 = v36 的 69 片
TEST_POS_FRAC = 0.5                          # 正樣本中一半從測試偽裂紋抽（否則會被 352 片訓練裂紋淹沒）


def log(m):
    os.makedirs(OUT, exist_ok=True)
    line = time.strftime("%m-%d %H:%M:%S ") + m
    print(line, flush=True)
    with open(f"{OUT}/log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


class DS(Dataset):
    """src 0 = 訓練集、1 = 測試集；(src, idx) 清單。"""
    def __init__(self, Xtr, Xte, pos, neg, n, seed):
        self.X = (Xtr, Xte)
        self.pos, self.neg, self.n, self.seed, self.epoch = pos, neg, n, seed, 0

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed * 1000003 + self.epoch * 100003 + i) & 0x7FFFFFFF)
        if rng.random() < 0.3:
            if rng.random() < 0.3:   # 合成裂紋
                s, j = self.neg[rng.integers(len(self.neg))]
                return to_t(aug(synth_crack(np.asarray(self.X[s][j]), rng), rng)), torch.tensor(1.0)
            te = [p for p in self.pos if p[0] == 1] if not hasattr(self, "_te") else self._te
            self._te = te
            if te and rng.random() < TEST_POS_FRAC:
                s, j = te[rng.integers(len(te))]
            else:
                s, j = self.pos[rng.integers(len(self.pos))]
            y = 1.0
        else:
            s, j = self.neg[rng.integers(len(self.neg))]
            y = 0.0
        return to_t(aug(np.asarray(self.X[s][j]), rng)), torch.tensor(y)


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
        x = torch.stack([to_t(np.asarray(X[j])) for j in idx[s:s + 128]]).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            p = (torch.sigmoid(net(x)) + torch.sigmoid(net(torch.flip(x, [3]))) + torch.sigmoid(net(torch.flip(x, [2])))) / 3
        out.append(p.float().squeeze(1).cpu().numpy())
    return np.concatenate(out)


def main():
    Xtr = np.load("outputs/eo_cls/train_crops.npy", mmap_mode="r")
    ytr = np.array([int(m["y"]) for m in csv.DictReader(open("outputs/eo_cls/train_meta.csv", encoding="utf-8"))])
    Xte = np.load("outputs/eo_cls/test_crops.npy", mmap_mode="r")
    a = list(csv.DictReader(open("outputs/eo_cls/cnx_final/test_prob.csv", encoding="utf-8")))
    b = list(csv.DictReader(open("outputs/eo_cls/cnx224_final/test_prob.csv", encoding="utf-8")))
    pct = lambda x: x.argsort().argsort() / len(x)  # noqa: E731
    base = (pct(np.array([float(r["prob"]) for r in a])) + pct(np.array([float(r["prob"]) for r in b]))) / 2
    keys = [r["key"] for r in a]
    stems = sorted({os.path.basename(k)[:-4] for k in keys})
    stem_of = [os.path.basename(k)[:-4] for k in keys]

    nb = neighbours("data/test/EO/image", stems)
    adj = {s: set() for s in stems}
    for x, lst in nb.items():
        for y, _ in lst:
            adj[x].add(y); adj[y].add(x)
    seen, blocks = set(), []
    for st in stems:
        if st in seen:
            continue
        q, comp = [st], []
        seen.add(st)
        while q:
            x = q.pop(0); comp.append(x)
            for y in sorted(adj[x]):
                if y not in seen:
                    seen.add(y); q.append(y)
        blocks += [comp[i:i + 10] for i in range(0, len(comp), 10)]
    nmod = {}
    for s in stem_of:
        nmod[s] = nmod.get(s, 0) + 1
    fold_of, load = {}, [0] * FOLDS
    for c in sorted(blocks, key=lambda c: -sum(nmod.get(s, 0) for s in c)):
        k = int(np.argmin(load))
        for s in c:
            fold_of[s] = k
        load[k] += sum(nmod.get(s, 0) for s in c)
    fold = np.array([fold_of[s] for s in stem_of])
    log(f"測試 EO 模組 {len(keys)}；各份 {load}")

    import json
    seed_sub = json.load(open(SEED, encoding="utf-8"))   # 2026-11-27：種子改用 v36 的 69 片裂紋（Public 已證實準），使用者同意偽標籤
    pos_te = {n for n, r in enumerate(a) if seed_sub[r["key"]][int(r["i"])]["label"] == "crack"}
    log(f"偽裂紋種子 {len(pos_te)} 片（{SEED}）")
    neg_te = set(np.where(base < (1 - NEG_PCT) + 0 * base)[0].tolist()) if False else set(np.where(pct(base) < NEG_PCT)[0].tolist())
    tr_pos = [(0, j) for j in np.where(ytr == 1)[0]]
    rng = np.random.default_rng(0)
    tr_neg_all = np.where(ytr == 0)[0]
    tr_neg = [(0, j) for j in rng.choice(tr_neg_all, min(10000, len(tr_neg_all)), replace=False)]
    oof = np.zeros(len(keys), np.float32)
    from sklearn.metrics import roc_auc_score
    for k in range(FOLDS):
        in_tr = np.where(fold != k)[0]
        pos = tr_pos + [(1, j) for j in in_tr if j in pos_te]
        neg = tr_neg + [(1, j) for j in in_tr if j in neg_te]
        torch.manual_seed(k)
        net = model().cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        scaler = torch.amp.GradScaler("cuda")
        lossf = nn.BCEWithLogitsLoss()
        ds = DS(Xtr, Xte, pos, neg, SPE, k)
        for ep in range(EPOCHS):
            ds.epoch = ep
            net.train()
            tot, n_ = 0.0, 0
            for xb, yb in DataLoader(ds, batch_size=48, num_workers=0):
                xb, yb = xb.cuda(), yb.cuda()
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = lossf(net(xb).squeeze(1), yb * 0.95 + 0.025)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                tot += loss.item(); n_ += 1
            sched.step()
            log(f"第 {k + 1}/{FOLDS} 份 epoch {ep + 1}/{EPOCHS} loss {tot / n_:.4f}（正 {len(pos)}、負 {len(neg)}）")
        te = np.where(fold == k)[0]
        oof[te] = predict(net, Xte, te)
        lab = np.array([1 if j in pos_te else (0 if j in neg_te else -1) for j in te])
        if (lab == 1).any() and (lab == 0).any():
            log(f"第 {k + 1} 份留出：偽標籤一致性 AUC {roc_auc_score(lab[lab >= 0], oof[te][lab >= 0]):.3f}")
    with open(f"{OUT}/oof.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["key", "i", "base", "oof"])
        for r, x, y in zip(a, base, oof):
            w.writerow([r["key"], r["i"], f"{x:.6f}", f"{y:.6f}"])
    log("完成 oof.csv")


if __name__ == "__main__":
    main()
