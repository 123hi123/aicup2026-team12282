# -*- coding: utf-8 -*-
"""實驗 04：調色盤一致性訓練（文獻：arXiv 2512.06504 palette-invariance loss；FedCSIS 偽彩色增強）。

    python tools/color_consist.py

只用訓練集標註。每片灰階訓練模組同時做「兩種不同上色」（測試配色 / inferno / hot … / 隨機色階），
ConvNeXt-Tiny 對兩者都算分類損失，另加特徵一致性損失 λ·‖e1 − e2‖²（要求不管上什麼色，判斷都一樣）。
驗證：留一群組 G01–G04（模擬上色，不可信，只擋退步）；
校正：真實彩色測試模組上和 v20 熱斑（Public 已證實）的一致度，與舊的 ResNet 隨機上色模型比。
輸出 outputs/color_consist/{log.txt, test_prob.csv}
"""
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_color_cls as T  # noqa: E402

OUT = "outputs/color_consist"
EPOCHS, SPE, LAM = 8, 12000, 1.0


def log(m):
    os.makedirs(OUT, exist_ok=True)
    line = time.strftime("%m-%d %H:%M:%S ") + m
    print(line, flush=True)
    with open(f"{OUT}/log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


class PairSet2(T.TrainSet):
    """兩次上色必須是同一片模組：自己做取樣，再呼叫 colourise 兩次。"""
    def __getitem__(self, i):
        import cv2
        d = self.d
        if self.eval_mode:
            return super().__getitem__(i)
        rng = np.random.default_rng((self.seed * 1_000_003 + self.epoch * 100_003 + i) & 0x7FFFFFFF)
        m = (self.pos if rng.random() < self.pos_frac else self.neg)
        m = m[rng.integers(len(m))]
        k = d["m_img"][m]
        gc = cv2.warpPerspective(d["grays"][k], T.crop_matrix(d["m_pts"][m], rng), (T.CW, T.CH), flags=cv2.INTER_LINEAR)
        fh, fv = rng.random() < 0.5, rng.random() < 0.5
        out = []
        for _ in range(2):
            col = self.colourise(gc, k, rng)
            if fh:
                col = col[:, ::-1]
            if fv:
                col = col[::-1]
            out.append(T.to_tensor(np.ascontiguousarray(col)))
        return out[0], out[1], torch.tensor(float(d["m_y"][m])), int(m)


def model():
    import torchvision
    net = torchvision.models.convnext_tiny(weights=torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    net.classifier[2] = nn.Linear(net.classifier[2].in_features, 1)
    return net


def fwd(net, x):
    e = net.classifier[1](net.classifier[0](net.avgpool(net.features(x))))
    return net.classifier[2](e).squeeze(1), e


def train(d, tr_idx, seed, tag, val_idx=None):
    torch.manual_seed(seed)
    net = model().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.amp.GradScaler("cuda")
    bce = nn.BCEWithLogitsLoss()
    ds = PairSet2(d, tr_idx, SPE, seed=seed)
    vl = None
    if val_idx is not None:
        vl = DataLoader(T.TrainSet(d, val_idx, 0, eval_mode=True), batch_size=128, num_workers=8, persistent_workers=True)
    for ep in range(EPOCHS):
        ds.epoch = ep
        net.train()
        t0, tot, tc, n = time.time(), 0.0, 0.0, 0
        for x1, x2, y, _ in DataLoader(ds, batch_size=48, num_workers=10, drop_last=True, pin_memory=True):
            x = torch.cat([x1, x2]).cuda(non_blocking=True); y = y.cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                lg, e = fwd(net, x)
                b = len(y)
                lc = ((e[:b].float() - e[b:].float()) ** 2).sum(1).mean() / e.shape[1] * 100
                loss = bce(lg[:b], y * 0.95 + 0.025) + bce(lg[b:], y * 0.95 + 0.025) + LAM * lc
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item(); tc += lc.item(); n += 1
        sched.step()
        msg = f"[{tag}] epoch {ep + 1}/{EPOCHS} loss {tot / n:.4f} 一致性 {tc / n:.4f} ({time.time() - t0:.0f}s)"
        if vl is not None and ep + 1 in (4, EPOCHS):
            from sklearn.metrics import average_precision_score, roc_auc_score
            p, yv, _ = T.predict(net, vl)
            k = max(1, int(len(yv) * 0.017))
            msg += f"  模擬驗證 AUC {roc_auc_score(yv, p):.3f} AP {average_precision_score(yv, p):.3f} 前1.7%精確 {yv[np.argsort(-p)[:k]].mean():.2f}"
        log(msg)
    return net


def main():
    d = T.prep()
    n = len(d["m_y"])
    for g in ("G01", "G02", "G03", "G04"):
        train(d, np.nonzero(d["m_g"] != g)[0], 0, f"留 {g}", val_idx=np.nonzero(d["m_g"] == g)[0])
    rows = T.test_rows()
    net = train(d, np.arange(n), 1, "全部")
    p, _, _ = T.predict(net, DataLoader(T.TestSet(rows), batch_size=128, num_workers=0))
    with open(f"{OUT}/test_prob.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["stem", "i", "prob"])
        for (s, i, _), v in zip(rows, p):
            w.writerow([s, i, f"{v:.6f}"])
    log("完成 test_prob.csv")


if __name__ == "__main__":
    main()
