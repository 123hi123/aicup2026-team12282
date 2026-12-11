# -*- coding: utf-8 -*-
"""只用訓練集：隨機上色（domain randomization）訓練偽彩色 IR 熱斑分類器（ResNet-18，ImageNet 預訓練權重）。

    python tools/train_color_cls.py speed                     # 量速度
    python tools/train_color_cls.py run --epochs 40 --spe 40000
        依序：留一群組 G01–G04（4 次，各自驗證）→ 全部訓練 3 個 seed → 預測真實偽彩色測試模組
        每一段完成就存檔，中斷後重跑會跳過已完成的部分。
輸出：outputs/color_cls/{fold_G0x.json, final_s{seed}.pt, test_prob.csv, log.txt}

訓練樣本：訓練集 IR 每片模組（solar_panel / hotspot），以模組為中心、1.8 倍大小拉正成 112×176（含鄰近模組，
可和鄰居比較）。每次取樣都重新上色：
  - 50%：依隨機一張真實偽彩色測試圖的溫度階分布做直方圖對齊；50%：隨機百分位拉色階 + gamma
  - 配色：60% 測試集估計的配色，其餘 inferno / magma / hot / plasma
  - 10% 保持原始灰階；JPEG 品質 55–95；框角點隨機抖動；水平/垂直翻轉
測試：直接用真實偽彩色影像（不轉灰階、不反查）裁同樣的範圍。
（真實測試圖只用來估計配色和溫度階分布，與 v20 相同；不使用測試答案，也不用測試圖訓練。）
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
from ir_preprocess_view import estimate_palette, is_color, palette_gray, read  # noqa: E402

OUT = "outputs/color_cls"
CW, CH, CTX = 112, 176, 1.8
QS = np.linspace(0, 100, 101)
SUB = r"D:\project\submissions\v6_demote_both.json"
WEIGHTS = os.path.join(os.path.expanduser("~"), ".cache", "torch", "hub", "checkpoints", "resnet18-f37072fd.pth")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
CMAPS = (cv2.COLORMAP_INFERNO, cv2.COLORMAP_MAGMA, cv2.COLORMAP_HOT, cv2.COLORMAP_PLASMA)


PATIENCE = 15  # 驗證 AP 連續 15 個 epoch 沒進步就停


def log(msg):
    os.makedirs(OUT, exist_ok=True)
    line = time.strftime("%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(os.path.join(OUT, "log.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def crop_matrix(points, rng=None):
    q = order_quad(points).astype(np.float64)
    c = q.mean(0)
    qe = c + (q - c) * CTX
    if rng is not None:
        span = np.linalg.norm(q[1] - q[0]) + 1e-6
        qe = qe + rng.normal(0, 0.04 * span, qe.shape)
    dst = np.float32([[0, 0], [CW - 1, 0], [CW - 1, CH - 1], [0, CH - 1]])
    return cv2.getPerspectiveTransform(qe.astype(np.float32), dst)


def prep():
    """訓練集索引 + 真實測試配色與溫度階分布（快取到 outputs/color_cls/prep.npz）"""
    path = os.path.join(OUT, "prep.npz")
    if os.path.exists(path):
        d = np.load(path, allow_pickle=True)
        return {k: d[k] for k in d.files}
    os.makedirs(OUT, exist_ok=True)
    cpaths = [p for p in sorted(glob.glob("data/test/IR/image/*.jpg")) if is_color(read(p))]
    pal = estimate_palette(cpaths)
    rq = []
    for p in cpaths:
        c = read(p)
        v = palette_gray(c, pal)[c.max(2) > 14].astype(np.float32)
        if v.size > 1000:
            rq.append(np.percentile(v, QS))
    with open("data/train_groups.csv", encoding="utf-8-sig") as f:
        g_of = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    stems, grays, qimg, mods = [], [], [], []
    for lp in sorted(glob.glob("data/train/IR/label/*.json")):
        s = os.path.basename(lp)[:-5]
        with open(lp, encoding="utf-8") as f:
            sh = [x for x in json.load(f)["shapes"] if x["label"] in ("solar_panel", "hotspot") and len(x["points"]) >= 3]
        if not sh:
            continue
        g = cv2.imread(f"data/train/IR/image/{s}.jpg", cv2.IMREAD_GRAYSCALE)
        fg = g[g > 8]
        if fg.size < 1000:
            continue
        k = len(stems)
        stems.append(s)
        grays.append(g)
        q = np.percentile(fg.astype(np.float32), QS) + np.arange(len(QS)) * 1e-3
        qimg.append(np.maximum.accumulate(q))
        for x in sh:
            pts = np.asarray(x["points"], np.float32)
            if len(pts) != 4:
                pts = cv2.boxPoints(cv2.minAreaRect(pts)).astype(np.float32)
            mods.append((k, pts, int(x["label"] == "hotspot"), g_of.get(s, "?")))
    d = dict(pal=np.clip(np.round(pal), 0, 255).astype(np.uint8), rq=np.array(rq), stems=np.array(stems),
             grays=np.stack(grays), qimg=np.array(qimg),
             m_img=np.array([m[0] for m in mods]), m_pts=np.stack([m[1] for m in mods]),
             m_y=np.array([m[2] for m in mods]), m_g=np.array([m[3] for m in mods]))
    np.savez(path, **d)
    return d


def to_tensor(bgr):
    rgb = bgr[:, :, ::-1].astype(np.float32) / 255.0
    return torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1).copy())


_D = None


def shared():
    """每個工作行程自己讀快取（Windows 無法把大陣列直接傳給子行程）。"""
    global _D
    if _D is None:
        dd = np.load(os.path.join(OUT, "prep.npz"), allow_pickle=True)
        _D = {k: dd[k] for k in dd.files}
    return _D


class TrainSet(Dataset):
    def __init__(self, d, idx, n, pos_frac=0.25, seed=0, eval_mode=False):
        self.idx, self.n, self.eval_mode = np.asarray(idx), n, eval_mode
        y = d["m_y"][self.idx]
        self.pos, self.neg = self.idx[y == 1], self.idx[y == 0]
        self.pos_frac, self.seed = pos_frac, seed
        self.epoch = 0
        self.rq_med = np.median(d["rq"], 0)

    @property
    def d(self):
        return shared()

    def __len__(self):
        return len(self.idx) if self.eval_mode else self.n

    def colourise(self, gc, k, rng):
        d = self.d
        v = gc.astype(np.float32)
        bg = gc <= 8
        if self.eval_mode:  # 固定：對齊到真實測試圖的中位分布 + 測試配色 + JPEG 90
            idx = np.interp(v, d["qimg"][k], self.rq_med)
            col = d["pal"][np.clip(np.round(idx), 0, 255).astype(np.uint8)]
            col[bg] = 0
            return cv2.imdecode(cv2.imencode(".jpg", col, [cv2.IMWRITE_JPEG_QUALITY, 90])[1], cv2.IMREAD_COLOR)
        if rng.random() < 0.10:
            col = cv2.merge([gc, gc, gc])
        else:
            qi = d["qimg"][k]
            if rng.random() < 0.5:
                idx = np.interp(v, qi, d["rq"][rng.integers(len(d["rq"]))])
            else:
                lo = np.interp(rng.uniform(0, 10), QS, qi)
                hi = np.interp(rng.uniform(60, 100), QS, qi)
                t = np.clip((v - lo) / max(hi - lo, 1.0), 0, 1) ** np.exp(rng.uniform(np.log(0.6), np.log(1.6)))
                idx = t * 255
            idx = np.clip(np.round(idx), 0, 255).astype(np.uint8)
            col = d["pal"][idx] if rng.random() < 0.6 else cv2.applyColorMap(idx, CMAPS[rng.integers(len(CMAPS))])
            col[bg] = 0
        q = int(rng.integers(55, 96))
        return cv2.imdecode(cv2.imencode(".jpg", col, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)

    def __getitem__(self, i):
        d = self.d
        if self.eval_mode:
            m = self.idx[i]
            rng = np.random.default_rng(12345 + int(m))
        else:
            rng = np.random.default_rng((self.seed * 1_000_003 + self.epoch * 100_003 + i) & 0x7FFFFFFF)
            m = (self.pos if rng.random() < self.pos_frac else self.neg)
            m = m[rng.integers(len(m))]
        k = d["m_img"][m]
        M = crop_matrix(d["m_pts"][m], None if self.eval_mode else rng)
        gc = cv2.warpPerspective(d["grays"][k], M, (CW, CH), flags=cv2.INTER_LINEAR)
        col = self.colourise(gc, k, rng)
        if not self.eval_mode:
            if rng.random() < 0.5:
                col = col[:, ::-1]
            if rng.random() < 0.5:
                col = col[::-1]
        return to_tensor(np.ascontiguousarray(col)), torch.tensor(float(d["m_y"][m])), int(m)


def make_model():
    import torchvision
    net = torchvision.models.resnet18(weights=None)
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    net.fc = nn.Linear(net.fc.in_features, 1)
    return net


def predict(net, loader):
    net.eval()
    ps, ys, ms = [], [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for x, y, m in loader:
            x = x.cuda(non_blocking=True)
            p = (torch.sigmoid(net(x)) + torch.sigmoid(net(torch.flip(x, [3]))) + torch.sigmoid(net(torch.flip(x, [2])))) / 3
            ps.append(p.float().squeeze(1).cpu().numpy())
            ys.append(y.numpy())
            ms.append(m.numpy())
    return np.concatenate(ps), np.concatenate(ys), np.concatenate(ms)


def train_one(d, tr_idx, epochs, spe, seed, tag, val_idx=None, workers=10):
    torch.manual_seed(seed)
    net = make_model().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=epochs * (spe // 64), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda")
    ds = TrainSet(d, tr_idx, spe, seed=seed)
    lossf = nn.BCEWithLogitsLoss()
    val_loader = None
    if val_idx is not None:
        val_loader = DataLoader(TrainSet(d, val_idx, 0, eval_mode=True), batch_size=128, num_workers=workers,
                                persistent_workers=True)
    hist = []
    best = (-1.0, 0, None)  # (AP, epoch, state)
    for ep in range(epochs):
        ds.epoch = ep
        loader = DataLoader(ds, batch_size=64, num_workers=workers, drop_last=True, pin_memory=True)
        net.train()
        t0, tot, nb = time.time(), 0.0, 0
        for x, y, _ in loader:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = lossf(net(x).squeeze(1), y * 0.95 + 0.025)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
            nb += 1
        msg = f"[{tag}] epoch {ep + 1}/{epochs} loss {tot / max(nb, 1):.4f} ({time.time() - t0:.0f}s)"
        if val_loader is not None and ((ep + 1) % 5 == 0 or ep + 1 == epochs):
            from sklearn.metrics import average_precision_score, roc_auc_score
            p, y, _ = predict(net, val_loader)
            auc, ap = roc_auc_score(y, p), average_precision_score(y, p)
            hist.append(dict(epoch=ep + 1, auc=auc, ap=ap))
            msg += f"  驗證 AUC {auc:.3f} AP {ap:.3f}"
            if ap > best[0] + 1e-3:
                best = (ap, ep + 1, {k: v.detach().clone() for k, v in net.state_dict().items()})
            elif ep + 1 - best[1] >= PATIENCE:
                log(msg + f"  → 連續 {PATIENCE} 個 epoch 沒進步，停止；最好的是第 {best[1]} 個 epoch（AP {best[0]:.3f}）")
                break
        log(msg)
    if best[2] is not None:
        net.load_state_dict(best[2])
    return net, hist, best[1]


def speed():
    d = prep()
    idx = np.arange(len(d["m_y"]))
    log(f"訓練模組 {len(idx)}，熱斑 {int(d['m_y'].sum())}；測試配色分布 {len(d['rq'])} 張")
    t = time.time()
    train_one(d, idx, 1, 6400, 0, "speed")  # 不驗證，回傳值不用
    log(f"6400 樣本一個 epoch：{time.time() - t:.0f}s")


def test_rows():
    with open(SUB, encoding="utf-8") as f:
        sub = json.load(f)
    rows = []
    for p in sorted(glob.glob("data/test/IR/image/*.jpg")):
        c = read(p)
        if not is_color(c):
            continue
        s = os.path.basename(p)[:-4]
        objs = sub.get(f"test/IR/image/{s}.jpg", [])
        for i, o in enumerate(objs):
            pts = np.asarray(o["points"], np.float32)
            if len(pts) == 2:
                (x0, y0), (x1, y1) = pts
                pts = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
            rows.append((s, i, pts))
    return rows


class TestSet(Dataset):
    def __init__(self, rows):
        self.rows = rows
        self.cache = {}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, j):
        s, i, pts = self.rows[j]
        if s not in self.cache:
            self.cache = {s: read(f"data/test/IR/image/{s}.jpg")}
        col = cv2.warpPerspective(self.cache[s], crop_matrix(pts), (CW, CH), flags=cv2.INTER_LINEAR)
        return to_tensor(col), torch.tensor(0.0), j


def run(args):
    d = prep()
    n = len(d["m_y"])
    log(f"開始：epochs {args.epochs}，每 epoch {args.spe} 樣本；訓練模組 {n}，熱斑 {int(d['m_y'].sum())}")
    best_eps = []
    for g in ("G01", "G02", "G03", "G04"):
        out = os.path.join(OUT, f"fold_{g}.json")
        if not os.path.exists(out):
            val = np.nonzero(d["m_g"] == g)[0]
            tr = np.nonzero(d["m_g"] != g)[0]
            _, hist, be = train_one(d, tr, args.epochs, args.spe, 0, f"留 {g}", val_idx=val, workers=args.workers)
            with open(out, "w", encoding="utf-8") as f:
                json.dump(dict(hist=hist, best_epoch=be), f)
        with open(out, encoding="utf-8") as f:
            best_eps.append(json.load(f)["best_epoch"])
    final_epochs = max(10, int(np.median(best_eps)))
    log(f"各組最好的 epoch：{best_eps} → 最終模型訓練 {final_epochs} 個 epoch")
    rows = test_rows()
    probs = []
    for seed in range(args.seeds):
        wpath = os.path.join(OUT, f"final_s{seed}.pt")
        ppath = os.path.join(OUT, f"test_prob_s{seed}.npy")
        if not os.path.exists(ppath):
            if os.path.exists(wpath):
                net = make_model().cuda()
                net.load_state_dict(torch.load(wpath))
            else:
                net, _, _ = train_one(d, np.arange(n), final_epochs, args.spe, seed, f"全部 seed{seed}", workers=args.workers)
                torch.save(net.state_dict(), wpath)
            loader = DataLoader(TestSet(rows), batch_size=128, num_workers=0)
            p, _, _ = predict(net, loader)
            np.save(ppath, p)
            log(f"seed{seed} 測試預測完成")
        probs.append(np.load(ppath))
    p = np.mean(probs, 0)
    with open(os.path.join(OUT, "test_prob.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["stem", "i", "prob"])
        for (s, i, _), v in zip(rows, p):
            w.writerow([s, i, f"{v:.6f}"])
    log(f"完成：test_prob.csv（{len(rows)} 片）；prob ≥ 0.5 有 {(p >= 0.5).sum()} 片")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("speed", "run"))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--spe", type=int, default=40000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    speed() if a.mode == "speed" else run(a)
