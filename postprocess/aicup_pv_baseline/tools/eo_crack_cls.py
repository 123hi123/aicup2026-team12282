# -*- coding: utf-8 -*-
"""EO 模組逐片判讀裂紋：裁切每片模組（拉正、高解析度）→ ResNet-18 分類 crack / 正常。

    python tools/eo_crack_cls.py crops            # 裁切訓練集與測試集模組 → outputs/eo_cls/{train,test}_crops.npy
    python tools/eo_crack_cls.py train --max-epochs 40
        驗證：G01 + G07（42 個裂紋，類型與 G04 不同）＋ G04 中 15% 的影像（依連拍相鄰度分段，避免近重複洩漏）
        早停：驗證 AP 連續 8 個 epoch 沒進步就停，保留最好的版本；最後用全部資料以最佳 epoch 數再訓練一次
    python tools/eo_crack_cls.py predict          # 測試集每片模組的裂紋機率 → outputs/eo_cls/test_prob.csv
只用官方訓練集標註訓練；測試圖只做推論。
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
from cell_grid import order_quad  # noqa: E402

OUT = "outputs/eo_cls"
CW, CH = [int(v) for v in os.environ.get("EO_CROP", "160x256").split("x")]   # 拉正後寬 × 高（長軸直立）；EO_CROP 環境變數可改尺寸
MARGIN = 1.08                                                                 # 外擴 8%
CSUF = "" if os.environ.get("EO_CROP", "160x256") == "160x256" else "_" + os.environ["EO_CROP"]
SUB = r"D:\project\submissions\v20.json"
WEIGHTS = os.path.join(os.path.expanduser("~"), ".cache", "torch", "hub", "checkpoints", "resnet18-f37072fd.pth")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def log(msg):
    os.makedirs(OUT, exist_ok=True)
    line = time.strftime("%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(os.path.join(OUT, "log.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def crop(img, points):
    q = order_quad(points).astype(np.float64)
    c = q.mean(0)
    q = c + (q - c) * MARGIN
    M = cv2.getPerspectiveTransform(q.astype(np.float32), np.float32([[0, 0], [CW - 1, 0], [CW - 1, CH - 1], [0, CH - 1]]))
    return cv2.warpPerspective(img, M, (CW, CH), flags=cv2.INTER_AREA)


def make_crops():
    os.makedirs(OUT, exist_ok=True)
    with open("data/train_groups.csv", encoding="utf-8-sig") as f:
        g_of = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    X, meta = [], []
    for lp in sorted(glob.glob("data/train/EO/label/*.json")):
        s = os.path.basename(lp)[:-5]
        with open(lp, encoding="utf-8") as f:
            sh = [x for x in json.load(f)["shapes"] if x["label"] in ("solar_panel", "crack") and len(x["points"]) >= 3]
        if not sh:
            continue
        img = cv2.imdecode(np.fromfile(f"data/train/EO/image/{s}.jpg", np.uint8), cv2.IMREAD_COLOR)
        for x in sh:
            X.append(crop(img, x["points"]))
            meta.append((s, g_of.get(s, "?"), int(x["label"] == "crack")))
    np.save(f"{OUT}/train_crops{CSUF}.npy", np.stack(X))
    with open(f"{OUT}/train_meta.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["stem", "group", "y"]); w.writerows(meta)
    log(f"訓練模組 {len(X)}，裂紋 {sum(m[2] for m in meta)}")
    with open(SUB, encoding="utf-8") as f:
        sub = json.load(f)
    X, meta = [], []
    for k in sorted(k for k in sub if "/EO/" in k):
        img = cv2.imdecode(np.fromfile("data/" + k, np.uint8), cv2.IMREAD_COLOR)
        for i, o in enumerate(sub[k]):
            pts = np.asarray(o["points"], np.float32)
            if len(pts) == 2:
                (x0, y0), (x1, y1) = pts
                pts = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
            X.append(crop(img, pts))
            meta.append((k, i, o["label"]))
    np.save(f"{OUT}/test_crops{CSUF}.npy", np.stack(X))
    with open(f"{OUT}/test_meta.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["key", "i", "label"]); w.writerows(meta)
    log(f"測試模組 {len(X)}")


STYLE, REFS = 0.0, None   # --style：以此機率把訓練模組的 LAB 分佈對齊到隨機一片測試模組（只用影像統計，不用答案）
QS = np.linspace(0, 1, 65)


def style_refs(n=3000, seed=0):
    Xt = np.load(f"{OUT}/test_crops{CSUF}.npy", mmap_mode="r")
    idx = np.random.default_rng(seed).choice(len(Xt), min(n, len(Xt)), replace=False)
    return [[np.quantile(c, QS) for c in cv2.split(cv2.cvtColor(np.asarray(Xt[j]), cv2.COLOR_BGR2LAB))] for j in sorted(idx)]


def style_match(im, ref):
    lab = cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_BGR2LAB)
    out = np.empty_like(lab)
    for c in range(3):
        sq, ix = np.unique(np.quantile(lab[..., c], QS), return_index=True)
        out[..., c] = np.clip(np.interp(lab[..., c].astype(np.float32), sq, ref[c][ix]), 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_LAB2BGR)


def aug(im, rng):
    if REFS is not None and rng.random() < STYLE:
        im = style_match(im, REFS[rng.integers(len(REFS))])
    if rng.random() < 0.5:
        im = im[:, ::-1]
    if rng.random() < 0.5:
        im = im[::-1]
    im = np.ascontiguousarray(im).astype(np.float32)
    im = im * rng.uniform(0.7, 1.3) + rng.uniform(-25, 25)          # 亮度、對比
    if rng.random() < 0.5:
        g = rng.uniform(0.7, 1.4)
        im = 255.0 * np.clip(im / 255.0, 0, 1) ** g                   # gamma
    if rng.random() < 0.3:                                           # 色偏
        im = im + rng.uniform(-15, 15, size=3)
    im = np.clip(im, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        im = cv2.GaussianBlur(im, (0, 0), rng.uniform(0.5, 1.5))
    if rng.random() < 0.3:                                           # 反光：隨機亮斑
        h, w = im.shape[:2]
        cx, cy, r = rng.integers(0, w), rng.integers(0, h), rng.integers(10, 40)
        m = np.zeros((h, w), np.float32)
        cv2.circle(m, (int(cx), int(cy)), int(r), 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), r / 2)[..., None]
        im = np.clip(im + m * rng.uniform(60, 160), 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        im = cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(50, 95))])[1], 1)
    return im


def synth_crack(im, rng):
    """在正常模組上畫程序生成的裂紋：白色細線、放射碎裂、白色碎點、暗色裂線（文獻：合成缺陷可打破「裂紋＝某場域」的捷徑）。"""
    im = im.copy()
    h, w = im.shape[:2]
    layer = np.zeros_like(im)
    mask = np.zeros((h, w), np.float32)
    kind = rng.integers(4)
    bright = int(rng.integers(190, 256))
    col = (bright, bright, bright) if kind != 3 else tuple(int(v) for v in rng.integers(10, 60, 3))
    if kind in (0, 3):                                   # 細線（白或暗），隨機折線 1–3 條
        for _ in range(int(rng.integers(1, 4))):
            x, y = rng.uniform(0, w), rng.uniform(0, h)
            ang = rng.uniform(0, 2 * np.pi)
            pts = [(x, y)]
            for _ in range(int(rng.integers(3, 9))):
                ang += rng.normal(0, 0.5)
                step = rng.uniform(8, 35)
                x, y = x + step * np.cos(ang), y + step * np.sin(ang)
                pts.append((x, y))
            p = np.round(np.array(pts)).astype(np.int32)
            th = int(rng.integers(1, 3))
            cv2.polylines(layer, [p], False, col, th)
            cv2.polylines(mask, [p], False, 1.0, th)
    elif kind == 1:                                      # 放射碎裂
        cx, cy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h
        for _ in range(int(rng.integers(5, 13))):
            ang = rng.uniform(0, 2 * np.pi)
            L = rng.uniform(15, 70)
            x2, y2 = cx + L * np.cos(ang), cy + L * np.sin(ang)
            cv2.line(layer, (int(cx), int(cy)), (int(x2), int(y2)), col, 1)
            cv2.line(mask, (int(cx), int(cy)), (int(x2), int(y2)), 1.0, 1)
    else:                                                # 白色碎點群
        cx, cy = rng.uniform(0.15, 0.85) * w, rng.uniform(0.15, 0.85) * h
        for _ in range(int(rng.integers(5, 30))):
            x, y = int(cx + rng.normal(0, 18)), int(cy + rng.normal(0, 18))
            ax = (int(rng.integers(1, 5)), int(rng.integers(1, 4)))
            cv2.ellipse(layer, (x, y), ax, float(rng.uniform(0, 180)), 0, 360, col, -1)
            cv2.ellipse(mask, (x, y), ax, float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
    a = cv2.GaussianBlur(mask, (0, 0), 0.7)[..., None] * rng.uniform(0.5, 0.95)
    return np.clip(im.astype(np.float32) * (1 - a) + layer.astype(np.float32) * a, 0, 255).astype(np.uint8)


def to_t(im):
    rgb = im[:, :, ::-1].astype(np.float32) / 255.0
    return torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1).copy())


class DS(Dataset):
    def __init__(self, X, y, idx, n=0, train=True, seed=0, pos_frac=0.3, synth=0.0):
        self.X, self.y, self.idx, self.n, self.train = X, y, np.asarray(idx), n, train
        self.pos = self.idx[y[self.idx] == 1]
        self.neg = self.idx[y[self.idx] == 0]
        self.seed, self.epoch, self.pos_frac, self.synth = seed, 0, pos_frac, synth

    def __len__(self):
        return self.n if self.train else len(self.idx)

    def __getitem__(self, i):
        if self.train:
            rng = np.random.default_rng((self.seed * 1000003 + self.epoch * 100003 + i) & 0x7FFFFFFF)
            if rng.random() < self.pos_frac:
                if rng.random() < self.synth:            # 合成裂紋：正常模組 + 程序生成裂紋，標為裂紋
                    j = self.neg[rng.integers(len(self.neg))]
                    return to_t(aug(synth_crack(np.asarray(self.X[j]), rng), rng)), torch.tensor(1.0)
                j = self.pos[rng.integers(len(self.pos))]
            else:
                j = self.neg[rng.integers(len(self.neg))]
            return to_t(aug(self.X[j], rng)), torch.tensor(float(self.y[j]))
        j = self.idx[i]
        return to_t(self.X[j]), torch.tensor(float(self.y[j]))


POOL = "avg"
SYNTH = 0.0
TAG = ""
LR = 3e-4


ARCH = "resnet18"


def model():
    import torchvision
    if ARCH == "convnext_t":   # PyTorch 官方 ImageNet 權重（2026-11-25 經使用者同意下載）
        net = torchvision.models.convnext_tiny(weights=torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        net.classifier[2] = nn.Linear(net.classifier[2].in_features, 1)
        return net
    net = torchvision.models.resnet18(weights=None)
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    net.fc = nn.Linear(net.fc.in_features, 1)
    if POOL == "max":   # 取最可疑的位置，避免小面積破損被整片平均稀釋（MIL 精神）
        net.avgpool = nn.AdaptiveMaxPool2d(1)
    return net


def odir():
    d = os.path.join(OUT, TAG) if TAG else OUT
    os.makedirs(d, exist_ok=True)
    return d


def run_pred(net, X, idx, bs=128):
    net.eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for s in range(0, len(idx), bs):
            x = torch.stack([to_t(X[j]) for j in idx[s:s + bs]]).cuda()
            p = (torch.sigmoid(net(x)) + torch.sigmoid(net(torch.flip(x, [3]))) + torch.sigmoid(net(torch.flip(x, [2])))) / 3
            out.append(p.float().squeeze(1).cpu().numpy())
    return np.concatenate(out)


def fit(X, y, tr, epochs, spe, seed, val=None, patience=8):
    from sklearn.metrics import average_precision_score, roc_auc_score
    torch.manual_seed(seed)
    net = model().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.05 if ARCH == "convnext_t" else 1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda")
    lossf = nn.BCEWithLogitsLoss()
    ds = DS(X, y, tr, n=spe, seed=seed, synth=SYNTH)
    best = (-1, 0, None)
    for ep in range(epochs):
        ds.epoch = ep
        net.train()
        t0, tot, nb = time.time(), 0.0, 0
        for xb, yb in DataLoader(ds, batch_size=48, num_workers=0, shuffle=False):
            xb, yb = xb.cuda(non_blocking=True), yb.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = lossf(net(xb).squeeze(1), yb * 0.95 + 0.025)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item(); nb += 1
        sched.step()
        msg = f"seed{seed} epoch {ep + 1}/{epochs} loss {tot / nb:.4f} ({time.time() - t0:.0f}s)"
        if val is not None:
            p = run_pred(net, X, val)
            yv = y[val]
            ap, auc = average_precision_score(yv, p), roc_auc_score(yv, p)
            msg += f"  驗證 AUC {auc:.3f} AP {ap:.3f}"
            if ap > best[0] + 1e-3:
                best = (ap, ep + 1, {k: v.detach().clone() for k, v in net.state_dict().items()})
            elif ep + 1 - best[1] >= patience:
                log(msg + f"  → 連續 {patience} 個 epoch 沒進步，停止；最好第 {best[1]} 個 epoch（AP {best[0]:.3f}）")
                break
        log(msg)
    if best[2] is not None:
        net.load_state_dict(best[2])
    return net, best[1]


def split(meta):
    """驗證 = G01 + G07 全部 + G04 依檔名排序後最後 15% 的影像（連續一段，減少近重複洩漏）。"""
    stems_g04 = sorted({m["stem"] for m in meta if m["group"] == "G04"})
    cut = set(stems_g04[int(len(stems_g04) * 0.85):])
    val = np.array([i for i, m in enumerate(meta) if m["group"] in ("G01", "G07") or m["stem"] in cut])
    tr = np.array([i for i in range(len(meta)) if i not in set(val.tolist())])
    return tr, val


def train(a):
    X = np.load(f"{OUT}/train_crops{CSUF}.npy", mmap_mode="r")
    meta = list(csv.DictReader(open(f"{OUT}/train_meta.csv", encoding="utf-8")))
    y = np.array([int(m["y"]) for m in meta])
    tr, val = split(meta)
    log(f"[{TAG or 'base'}] pool={POOL} synth={SYNTH}：訓練 {len(tr)}（裂紋 {y[tr].sum()}），驗證 {len(val)}（裂紋 {y[val].sum()}）")
    X = np.ascontiguousarray(X)
    global REFS
    if STYLE > 0:
        REFS = style_refs()
        log(f"測試風格對齊：機率 {STYLE}，參考模組 {len(REFS)} 片")
    _, best_ep = fit(X, y, tr, a.max_epochs, a.spe, 0, val=val)
    if a.seeds == 0:
        return
    final_ep = max(5, best_ep)
    log(f"最佳 epoch {best_ep} → 全部資料訓練 {final_ep} 個 epoch × {a.seeds} 個 seed")
    for s in range(a.seeds):
        net, _ = fit(X, y, np.arange(len(y)), final_ep, a.spe, s + 1)
        torch.save(net.state_dict(), f"{odir()}/final_s{s}.pt")


def predict(a):
    X = np.load(f"{OUT}/test_crops{CSUF}.npy", mmap_mode="r")
    meta = list(csv.DictReader(open(f"{OUT}/test_meta.csv", encoding="utf-8")))
    ps = []
    for w in sorted(glob.glob(f"{odir()}/final_s*.pt")):
        net = model().cuda()
        net.load_state_dict(torch.load(w))
        ps.append(run_pred(net, X, np.arange(len(X))))
    p = np.mean(ps, 0)
    with open(f"{odir()}/test_prob.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["key", "i", "label", "prob"])
        for m, v in zip(meta, p):
            w.writerow([m["key"], m["i"], m["label"], f"{v:.6f}"])
    lab = np.array([m["label"] for m in meta])
    log(f"測試預測完成（{len(ps)} 個模型）；prob ≥ 0.5：{(p >= 0.5).sum()}；原本 crack 的中位機率 {np.median(p[lab == 'crack']):.3f}，其他 {np.median(p[lab != 'crack']):.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("crops", "train", "predict"))
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--spe", type=int, default=12000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--pool", choices=("avg", "max"), default="avg")
    ap.add_argument("--synth", type=float, default=0.0, help="正樣本中用合成裂紋的比例")
    ap.add_argument("--tag", default="")
    ap.add_argument("--arch", choices=("resnet18", "convnext_t"), default="resnet18")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--style", type=float, default=0.0, help="訓練時對齊測試模組色彩分佈的機率")
    a = ap.parse_args()
    POOL, SYNTH, TAG, ARCH, LR, STYLE = a.pool, a.synth, a.tag, a.arch, a.lr, a.style
    {"crops": lambda: make_crops(), "train": lambda: train(a), "predict": lambda: predict(a)}[a.mode]()
