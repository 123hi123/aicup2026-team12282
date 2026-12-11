# -*- coding: utf-8 -*-
"""IR 熱斑自我訓練 v2（全自動、無人工標註），做法同 eo_selftrain.py（裂紋已驗證有效）。

    python tools/ir_selftrain2.py

統一灰階領域：灰階測試圖直接用；彩色測試圖用調色盤反查成灰階溫度（palette_gray）。
正樣本：訓練集真實灰階熱斑 + 測試集種子熱斑（SEED 提交檔的 hotspot，Public 已證實）；一半從測試種子抽。
負樣本：訓練集正常 + 測試集「種子 solar_panel 且灰階分類器排名後 70%」。
交叉擬合：測試 IR 依相鄰畫面分場景，大場景切成 10 張一塊，分 5 份；每份由其他 4 份 + 全部訓練集訓練的模型預測。
輸出：outputs/ir_self2/oof.csv（key, i, seed, oof）
"""
import csv
import glob
import json
import os
import pickle
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eo_crack_vote import neighbours  # noqa: E402
from gray_cls import aug, crops_train, model, predict, to_t  # noqa: E402
from ir_preprocess_view import estimate_palette, is_color, palette_gray, read  # noqa: E402
from train_color_cls import CH, CW, crop_matrix  # noqa: E402

OUT = "outputs/ir_self2"
SEED = r"D:\project\submissions\v46.json"
FOLDS, EPOCHS, SPE, TEST_POS_FRAC, NEG_PCT = 5, 6, 12000, 0.5, 0.70


def log(m):
    os.makedirs(OUT, exist_ok=True)
    line = time.strftime("%m-%d %H:%M:%S ") + m
    print(line, flush=True)
    with open(f"{OUT}/log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def test_crops(sub):
    p = f"{OUT}/test.npz"
    if os.path.exists(p):
        d = np.load(p, allow_pickle=True)
        return d["X"], list(map(tuple, d["meta"]))
    paths = sorted(glob.glob("data/test/IR/image/*.jpg"))
    col = [q for q in paths if is_color(read(q))]
    pal = estimate_palette(col)
    cols = set(col)
    X, meta = [], []
    for q in paths:
        k = "test/IR/image/" + os.path.basename(q)
        objs = sub.get(k, [])
        if not objs:
            continue
        img = read(q)
        if q in cols:
            g = palette_gray(img, pal)
            g = np.clip(g, 0, 255).astype(np.uint8)
        else:
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        for i, o in enumerate(objs):
            pts = np.asarray(o["points"], np.float32)
            if len(pts) != 4:
                pts = cv2.boxPoints(cv2.minAreaRect(pts)).astype(np.float32)
            X.append(cv2.warpPerspective(g, crop_matrix(pts), (CW, CH), flags=cv2.INTER_LINEAR))
            meta.append((k, str(i), "color" if q in cols else "gray"))
    X = np.stack(X)
    np.savez(p, X=X, meta=np.array(meta))
    return X, meta


class DS(Dataset):
    def __init__(self, Xtr, Xte, pos, neg, seed):
        self.X = (Xtr, Xte)
        self.pos, self.neg, self.seed, self.epoch = pos, neg, seed, 0
        self.te = [p for p in pos if p[0] == 1]

    def __len__(self):
        return SPE

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed * 1000003 + self.epoch * 100003 + i) & 0x7FFFFFFF)
        if rng.random() < 0.3:
            lst = self.te if self.te and rng.random() < TEST_POS_FRAC else self.pos
            (s, j), t = lst[rng.integers(len(lst))], 1.0
        else:
            (s, j), t = self.neg[rng.integers(len(self.neg))], 0.0
        return to_t(aug(self.X[s][j], rng)), torch.tensor(t)


def main():
    os.makedirs(OUT, exist_ok=True)
    sub = json.load(open(SEED, encoding="utf-8"))
    Xte, meta = test_crops(sub)
    Xtr, ytr, _ = crops_train()
    keys = [m[0] for m in meta]
    stem_of = [os.path.basename(k)[:-4] for k in keys]
    stems = sorted(set(stem_of))
    seed = np.array([sub[k][int(i)]["label"] == "hotspot" for k, i, _ in meta])
    log(f"測試 IR 模組 {len(meta)}（彩色 {sum(m[2] == 'color' for m in meta)}）；種子熱斑 {seed.sum()}")

    cache = f"{OUT}/nb.pkl"
    if os.path.exists(cache):
        nb = pickle.load(open(cache, "rb"))
    else:
        nb = neighbours("data/test/IR/image", stems)
        pickle.dump(nb, open(cache, "wb"))
    adj = {s: set() for s in stems}
    for x, lst in nb.items():
        for y, _ in lst:
            if x in adj and y in adj:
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
    log(f"各份模組數 {load}")

    # 測試負樣本：非種子，且用「只用訓練集」的初始模型排名後 70%（初始模型同時當 base 分數）
    bpath = f"{OUT}/base.npy"
    if os.path.exists(bpath):
        base = np.load(bpath)
    else:
        from gray_cls import fit
        net = fit(Xtr, np.where(ytr == 1)[0], np.where(ytr == 0)[0], 7)
        base = predict(net, Xte, np.arange(len(Xte)))
        np.save(bpath, base); del net
    pb = base.argsort().argsort() / len(base)
    neg_te = (~seed) & (pb < NEG_PCT)
    tr_pos = [(0, j) for j in np.where(ytr == 1)[0]]
    rng = np.random.default_rng(0)
    tr_neg = [(0, j) for j in rng.choice(np.where(ytr == 0)[0], 10000, replace=False)]
    oof = np.zeros(len(meta), np.float32)
    from sklearn.metrics import roc_auc_score
    for k in range(FOLDS):
        tr = fold != k
        pos = tr_pos + [(1, j) for j in np.where(tr & seed)[0]]
        neg = tr_neg + [(1, j) for j in np.where(tr & neg_te)[0]]
        torch.manual_seed(k)
        net = model().cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        scaler = torch.amp.GradScaler("cuda")
        lossf = nn.BCEWithLogitsLoss()
        ds = DS(Xtr, Xte, pos, neg, k)
        for ep in range(EPOCHS):
            ds.epoch = ep
            net.train()
            tot, n_ = 0.0, 0
            for xb, yb in DataLoader(ds, batch_size=64, num_workers=0):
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
        lab = np.where(seed[te], 1, np.where(neg_te[te], 0, -1))
        if (lab == 1).any() and (lab == 0).any():
            log(f"第 {k + 1} 份留出：種子熱斑 vs 偽正常 AUC {roc_auc_score(lab[lab >= 0], oof[te][lab >= 0]):.3f}"
                f"（初始模型 {roc_auc_score(lab[lab >= 0], base[te][lab >= 0]):.3f}）")
        del net
    with open(f"{OUT}/oof.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["key", "i", "kind", "seed", "base", "oof"])
        for (k, i, kd), s, b, v in zip(meta, seed, base, oof):
            w.writerow([k, i, kd, int(s), f"{b:.6f}", f"{v:.6f}"])
    log("完成 oof.csv")


if __name__ == "__main__":
    main()
