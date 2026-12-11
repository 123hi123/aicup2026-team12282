# -*- coding: utf-8 -*-
"""EO 模組 PatchCore 異常分數（ResNet-18 ImageNet，layer2+layer3，不需訓練）。

    python tools/eo_patchcore.py val      # 記憶庫只用「訓練切分」的正常模組 → 驗證集 AUC/AP（含同張影像 robust z 版本）
    python tools/eo_patchcore.py test     # 記憶庫用全部訓練正常模組 → outputs/eo_cls/test_patchcore.csv

特徵：layer2（stride 8）＋ layer3（上採樣）串接 384 維，3×3 平均池化後再 2×2 下採樣 → 每片模組 10×16 個 patch。
記憶庫：每片正常模組隨機取 4 個 patch，上限 120,000 個。分數：patch 到記憶庫最近距離，取前 3 大的平均。
同張影像正規化：模組分數減去同張影像中位數、除以 1.4826×MAD（下限為全體 MAD 的 0.2 倍）。
"""
import argparse
import csv
import sys
import os

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eo_crack_cls import OUT, WEIGHTS, MEAN, STD, split  # noqa: E402

BANK_MAX, PER_IMG = 120_000, 4


def backbone():
    import torchvision
    net = torchvision.models.resnet18(weights=None)
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    return net.cuda().eval().half()


@torch.no_grad()
def feats(net, X, idx, bs=192):
    mean = torch.tensor(MEAN[::-1].copy()).view(1, 3, 1, 1).cuda().half()  # 影像是 BGR，先轉換順序
    std = torch.tensor(STD[::-1].copy()).view(1, 3, 1, 1).cuda().half()
    for s in range(0, len(idx), bs):
        x = torch.from_numpy(np.stack([X[j] for j in idx[s:s + bs]])).cuda().half().permute(0, 3, 1, 2)[:, [2, 1, 0]] / 255.0
        x = (x - mean[:, [2, 1, 0]]) / std[:, [2, 1, 0]]
        h = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        l2 = net.layer2(net.layer1(h))
        l3 = net.layer3(l2)
        f = torch.cat([l2, F.interpolate(l3, size=l2.shape[-2:], mode="bilinear", align_corners=False)], 1)
        f = F.avg_pool2d(f, 3, 1, 1)
        f = F.avg_pool2d(f, 2)                       # 每片 10×16 個 patch
        yield s, f.flatten(2).transpose(1, 2)        # (B, P, 384)


def build_bank(net, X, idx, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for _, f in feats(net, X, idx):
        B, P, D = f.shape
        pick = torch.from_numpy(rng.integers(0, P, size=(B, PER_IMG))).cuda()
        parts.append(torch.gather(f, 1, pick[..., None].expand(-1, -1, D)).reshape(-1, D))
    bank = torch.cat(parts)
    if len(bank) > BANK_MAX:
        bank = bank[torch.from_numpy(rng.choice(len(bank), BANK_MAX, replace=False)).cuda()]
    return bank.contiguous()


@torch.no_grad()
def score(net, X, idx, bank):
    bn = (bank.float() ** 2).sum(1)
    out = np.zeros(len(idx), np.float32)
    for s, f in feats(net, X, idx, bs=96):
        B, P, D = f.shape
        q = f.reshape(-1, D)
        mins = []
        for c in range(0, len(q), 2048):   # 分段計算，避免顯示記憶體不足
            qc = q[c:c + 2048]
            d = (qc.float() ** 2).sum(1, keepdim=True) + bn[None] - 2 * (qc @ bank.T).float()
            mins.append(d.clamp_min(0).min(1).values)
            del d
        nn_d = torch.cat(mins).sqrt().view(B, P)
        out[s:s + B] = nn_d.topk(3, dim=1).values.mean(1).cpu().numpy()
    return out


def per_image_z(sc, groups):
    z = np.zeros_like(sc)
    floor = 0.2 * np.median(np.abs(sc - np.median(sc))) * 1.4826
    by = {}
    for i, g in enumerate(groups):
        by.setdefault(g, []).append(i)
    for g, ii in by.items():
        v = sc[ii]
        med = np.median(v)
        mad = max(np.median(np.abs(v - med)) * 1.4826, floor, 1e-6)
        z[ii] = (v - med) / mad
    return z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("val", "test"))
    a = ap.parse_args()
    from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC
    Xtr = np.load(f"{OUT}/train_crops.npy", mmap_mode="r")
    meta = list(csv.DictReader(open(f"{OUT}/train_meta.csv", encoding="utf-8")))
    y = np.array([int(m["y"]) for m in meta])
    net = backbone()
    if a.mode == "val":
        tr, val = split(meta)
        bank = build_bank(net, Xtr, tr[y[tr] == 0])
        print("記憶庫", tuple(bank.shape))
        sc = score(net, Xtr, val, bank)
        z = per_image_z(sc, [meta[i]["stem"] for i in val])
        yv = y[val]
        print(f"驗證（裂紋 {yv.sum()}/{len(yv)}）：PatchCore 原始分數 AUC {AUC(yv, sc):.3f} AP {AP(yv, sc):.3f}；同張影像 z AUC {AUC(yv, z):.3f} AP {AP(yv, z):.3f}")
        for g in ("G01", "G04", "G07"):
            k = np.array([meta[i]["group"] == g for i in val])
            if 0 < yv[k].sum() < k.sum():
                print(f"  {g}: 原始 AUC {AUC(yv[k], sc[k]):.3f} AP {AP(yv[k], sc[k]):.3f}｜z AUC {AUC(yv[k], z[k]):.3f} AP {AP(yv[k], z[k]):.3f}")
    else:
        bank = build_bank(net, Xtr, np.where(y == 0)[0])
        Xte = np.load(f"{OUT}/test_crops.npy", mmap_mode="r")
        tmeta = list(csv.DictReader(open(f"{OUT}/test_meta.csv", encoding="utf-8")))
        sc = score(net, Xte, np.arange(len(tmeta)), bank)
        z = per_image_z(sc, [m["key"] for m in tmeta])
        with open(f"{OUT}/test_patchcore.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["key", "i", "pc", "pc_z"])
            for m, s, zz in zip(tmeta, sc, z):
                w.writerow([m["key"], m["i"], f"{s:.5f}", f"{zz:.4f}"])
        print(f"測試 {len(tmeta)} 片完成；z > 4 的有 {(z > 4).sum()} 片")


if __name__ == "__main__":
    main()
